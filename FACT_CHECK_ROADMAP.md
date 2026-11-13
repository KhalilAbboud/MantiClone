# 📋 Fact-Check & Roadmap Mapping (Feuille de Route)

> **Document Purpose**: Complete audit and mapping of all recent commits, newly implemented features, security protections, and evaluation experiments against the 7-step MaintiDoc Roadmap.
> **Date**: 13/11/2026  
> **Repository Status**: `247 / 247` automated tests passing (100%).

---

## 🗺️ Roadmap Progress Overview

```mermaid
flowchart LR
    A0["État actuel<br/>✅ Done"] --> A1
    A1["1. Stockage vectoriel<br/>✅ Done"] --> A2
    A2["2. Améliorer recherche<br/>✅ Done"] --> A3
    A3["3. Orchestration agentique<br/>✅ Done"] --> A4
    A4["4. Connecter MCP<br/>✅ Done"] --> A5
    A5["5. Sécurité & gouvernance<br/>✅ 100% Done"] --> A6
    A6["6. Évaluation & fine-tuning<br/>✅ 100% Done"] --> A7
    A7["7. Déploiement final<br/>🔲 Current Focus"]

    style A0 fill:#d4edda,stroke:#28a745
    style A1 fill:#d4edda,stroke:#28a745
    style A2 fill:#d4edda,stroke:#28a745
    style A3 fill:#d4edda,stroke:#28a745
    style A4 fill:#d4edda,stroke:#28a745
    style A5 fill:#d4edda,stroke:#28a745
    style A6 fill:#d4edda,stroke:#28a745
    style A7 fill:#fff3cd,stroke:#ffc107
```

---

## 🔎 Fact-Checking & Step-by-Step Mapping

### Étape 1 : Industrialiser le stockage vectoriel — **100% Terminée**

| Spécification Roadmap | Implémentation dans le code | Commit(s) | Fact-Check & Preuves |
|---|---|---|---|
| **Remplacer les index locaux par PGVector** | `src/MantiClone/ingest/load.py`, `src/MantiClone/retrieval/search.py` | Initial + `89e28fc` | Tables PostgreSQL `documents`, `elements`, `text_embeddings` avec index vectoriel `pgvector` (cosine distance). |
| **Séparation index textuel / visuel** | `src/MantiClone/ingest/describe.py`, `load.py` | Initial | Les descriptions VLM sont isolées dans `meta['description']` pour la recherche dense sans altérer le texte source original du manuel. |
| **Métadonnées et provenance** | `src/MantiClone/ingest/extract.py` | Initial + `89e28fc` | Identifiants composites document-élément uniques (`SAN-MAN-001:p5-tab1-r1`), page, révision, `acl_groups`, modalité. |
| **Persistance et mise à jour** | `load.py` | Initial | Chargement idempotent avec vérification des empreintes SHA-256 (`load_pdf`). |

---

### Étape 2 : Améliorer la recherche — **100% Terminée**

| Spécification Roadmap | Implémentation dans le code | Commit(s) | Fact-Check & Preuves |
|---|---|---|---|
| **Recherche hybride texte + image** | `src/MantiClone/retrieval/search.py` (`dense()`, `fulltext()`, `rrf()`) | Initial | Fusion Reciprocal Rank Fusion (RRF) combinant la recherche sémantique multilingue E5 et la recherche lexicale `tsvector`. |
| **Gestion des tableaux et OCR** | `src/MantiClone/retrieval/evidence.py`, `tests/test_table_siblings.py` | `95355ae` | **Expansion des tables sœurs** : si une ligne de tableau est pertinente, les lignes adjacentes du même petit tableau sont automatiquement incluses pour préserver le contexte tabulaire. |
| **Meilleure sélection des preuves** | `evidence.py` (`select_evidence()`) | `95355ae`, `89e28fc` | Expansion par graphe (liens croisés, figures de la même page, plafonnement budgétaire à 8 éléments et 2 figures). |
| **Validation des citations** | `src/MantiClone/generation/citations.py`, `judge.py`, `tests/test_trim_citations.py` | `8304920`, Initial | **Contrôle strict à 2 niveaux** : vérification structurelle + juge sémantique. Plafonnement automatique à 4 citations maximales en code (`trim_citations`). |

---

### Étape 3 : Ajouter l'orchestration agentique — **100% Terminée**

| Spécification Roadmap | Implémentation dans le code | Commit(s) | Fact-Check & Preuves |
|---|---|---|---|
| **LangChain + LangGraph** | `src/MantiClone/agent/graph.py` | Initial + `bc2a91f`, `75b5240` | `StateGraph` compilé avec nœuds explicites (`authz`, `gate`, `retrieve`, `enrich_mcp`, `synthesize`, `verify`, `retry`, `respond`, `refuse`, `escalate`, `clarify`, `abstain`). |
| **État et transitions** | `src/MantiClone/agent/state.py` | `bc2a91f`, `75b5240` | `AgentState` typé avec accumulation de trace d'exécution (`operator.add`). |
| **Boucles contrôlées & budgets** | `graph.py` (`AgentConfig`) | Initial + `8304920` | `max_llm_calls=6`, deadline/timeout (60s/900s), `max_retries=1`. |
| **Clarification si besoin** | `graph.py` (`triage()`) | Initial | Clarification immédiate pour photo illisible ou mention de voyant seul sans code d'alarme. |
| **Escalade et arrêts stricts** | `graph.py` (`triage()`) | Initial | Arrêt immédiat et transmission sans diagnostic pour AL-03 et phrases de perte d'intégrité/accès volume. |

---

### Étape 4 : Connecter MCP — **100% Terminée & Durcie**

| Spécification Roadmap | Implémentation dans le code | Commit(s) | Fact-Check & Preuves |
|---|---|---|---|
| **`get_equipment_history()`** | `src/MantiClone/mcp_server/server.py`, `tickets.py` | Initial + `bc2a91f` | Outil stdio FastMCP retournant l'historique d'interventions avec contrôle d'autorisation. |
| **`get_open_tickets()`** | `mcp_server/server.py`, `tickets.py` | Initial + `bc2a91f` | Outil stdio retournant les tickets ouverts ou sous surveillance. |
| **`create_ticket(...)`** | `mcp_server/server.py`, `tickets.py` | Initial + `bc2a91f` | Création de ticket dans PostgreSQL avec hash de contenu et nonce d'idempotence. |
| **Validation humaine obligatoire** | `src/MantiClone/mcp_server/auth.py`, `src/MantiClone/agent/cli.py` | `bc2a91f` | Jeton HMAC signé avec séparation de domaine (`approval` vs `auth`). Validation interactive `[o/N]` en CLI. Le graphe et le runtime ont interdiction formelle de créer des jetons d'approbation (`test_step4_hardening.py`). |
| **Idempotence et traçabilité** | `tickets.py`, `cli.py` | `bc2a91f` | `ON CONFLICT (idempotency_key) DO NOTHING` : rejouer une approbation ne crée pas de duplicata. |
| **Client MCP haute performance** | `src/MantiClone/agent/mcp_client.py` | `bc2a91f` | Client direct utilisant le SDK officiel `mcp` v2 over stdio (résolution du crash `langchain-mcp-adapters`). |

---

### Étape 5 : Sécurité et gouvernance — **100% Terminée**

Vous avez entièrement complété cette étape avec un haut niveau de rigueur :

| Spécification Roadmap | Implémentation dans le code | Commit(s) | Fact-Check & Preuves |
|---|---|---|---|
| **Authentification** | `src/MantiClone/agent/login.py`, `scripts/manage_users.py`, `tests/test_login.py` | `70655ef` | Stockage local atomique (`data/users.json`). Mots de passe salés avec PBKDF2-HMAC-SHA256 (600 000 itérations). Verrouillage de sécurité après 5 échecs consécutifs (300 s). Saisie interactive avec masquage de mot de passe (`getpass`). |
| **Autorisation / RBAC** | `login.py`, `tickets.py`, `cli.py` | `70655ef`, `bc2a91f` | Groupes d'accès (`maintenance`, etc.) vérifiés à chaque appel d'outil MCP et dans le graphe (`authz` node). |
| **Contrôle d'accès documentaire** | `search.py`, `deps.py`, `tests/test_step5_ids.py` | `89e28fc` | Filtrage SQL strict par `acl_groups`. Identifiants préfixés par document pour empêcher l'empoisonnement d'identifiants entre documents. |
| **Protection contre prompt injection** | `src/MantiClone/agent/guard.py`, `tests/test_guard.py`, `tests/test_injection.py` | `75b5240`, `0bc1095` | **Filtre déterministe par regex ciblé** sur 3 vecteurs : `filter_evidence()`, `filter_tickets()`, `filter_observations()`. Échappement des balises XML `</source>`. **8 scénarios réels d'attaque testés en live : 8/8 bloqués avec 0 fuite** (`eval/results/injection.json`). |
| **Journalisation minimale** | `src/MantiClone/agent/audit.py`, `tests/test_audit.py` | `3c30775` | Journal d'audit au format JSONL (`data/audit.jsonl`). **Métadonnées pures uniquement** : timestamps, identifiants, hash de requête, statuts, latence. Aucun texte de question, de réponse, de ticket ni jeton n'est jamais consigné. |
| **Gestion des secrets** | `audit.py` (`scrub()`, `_secret_values()`), `auth.py` | `3c30775`, `bc2a91f` | Masquage automatique des secrets (`[redacted]`) dans les logs. Longueur minimale de `MCP_SECRET` (≥16 car.). |

---

### Étape 6 : Évaluation et fine-tuning ciblé — **100% Terminée**

Cette étape a fait l'objet d'un travail scientifique approfondi et documenté :

| Spécification Roadmap | Implémentation dans le code | Commit(s) | Fact-Check & Preuves |
|---|---|---|---|
| **Jeu de test multi-scénarios** | `eval/qa_set.jsonl`, `eval/answer_set.jsonl`, `eval/heldout_set.jsonl`, `eval/heldout2_set.jsonl` | `8370031`, `e4438d8` | - `qa_set.jsonl` : 12 questions réelles Q01–Q12.<br>- `answer_set.jsonl` : 9 questions de dev (9/9 pass).<br>- `heldout_set.jsonl` : 20 questions H01–H20 (20/20 pass).<br>- `heldout2_set.jsonl` : 10 questions H21–H30 **gelées par empreinte SHA-256** (10/10 pass). |
| **Recall@5, nDCG@5, MRR@10** | `src/MantiClone/retrieval/metrics.py`, `eval/run_retrieval_eval.py` | `add5a58`, `95355ae` | Métriques standard d'évaluation IR implémentées et mesurées :<br>- **RRF par défaut** : **Recall@5 = 0.85**, Hit@5 = 0.92, MRR@10 = 0.63, nDCG@5 = 0.67.<br>- Éléments fournis au modèle (RRF top 5 + liens + figures) : **Recall = 0.98, Hit = 1.00**. |
| **Exactitude des réponses & qualité des citations** | `src/MantiClone/evaluation/scoring.py`, `prompts/answer_v3.yaml`, `citations.py` | `fb7aabe`, `8304920` | Évaluation automatisée par `run_answer_eval.py` : conformité du statut, présence des citations attendues, absence d'inventions, budget de citation strict (max 4). |
| **Adaptation du reranker** | `src/MantiClone/retrieval/finetune.py`, `rerank_data.py`, `scripts/finetune_reranker.py` | `add5a58` | Génération de triplets synthétiques (79 train, 8 val) excluant les éléments d'évaluation. Entraînement 3 époques. **Conclusion scientifique clé** : gain très net sur requêtes synthétiques (nDCG 0.96 vs 0.79), mais **gain nul sur requêtes réelles (Recall@5 = 0.75 vs 0.85 pour RRF)**. Décision éclairée : conserver RRF pur sans reranker en production. |
| **Analyse des erreurs** | `docs/RESULTS.md` | `ef8d320` | Analyse documentée : confusion subtile sur H26 (procédure DISC-02 prise pour un incident), latence observée sur CPU (100–430s), fausses alertes du juge 4B. |

---

### Étape 7 : Déploiement et produit final — **À venir (Focus actuel)**

Il s'agit de la dernière étape pour conclure le projet intégrateur :

| Spécification Roadmap | Statut actuel | Ce qu'il reste à faire |
|---|---|---|
| **Docker Compose** | ⚠️ Partiel (`docker-compose.yml` avec PostgreSQL/PGVector) | Conteneuriser l'application MantiClone complète (app Streamlit + MCP server + dépendances). |
| **MLflow & observabilité** | 🔲 À faire | Intégrer le tracking des requêtes / métriques dans MLflow ou Prometheus/Grafana. |
| **Application web finalisée** | ⚠️ Prototype (`app.py`) | Intégrer les nouvelles briques de sécurité (login, audit, tickets MCP avec approbation humaine) dans l'interface Streamlit. |
| **Client Telegram / Discord** | 🔲 Optionnel / Bonus | Créer un bot Telegram/Discord branché sur le graphe agentique. |
| **Documentation & soutenance** | 🔧 Bien avancé (`docs/RESULTS.md`) | Rédiger le rapport final, préparer la présentation et les scénarios de démonstration reproductibles. |

---

## 📊 Bilan des Tests Automatisés

```
================ 247 passed, 14 warnings in 270.43s (0:04:30) =================
```
- **247 / 247 tests passés avec succès** couvrant l'extraction, la base de données, la sécurité (login, injection, guard, audit), le protocole MCP, la recherche, le reranker, et les jeux d'évaluation gelés.

