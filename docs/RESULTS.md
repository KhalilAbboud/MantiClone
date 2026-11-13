# MaintiDoc : résultats d'évaluation (état au 13/11/2026)

Matériel : portable i5-8365U, 8 Go, sans GPU. Modèle de réponse : qwen3-vl:4b-instruct (Ollama). Corpus : un seul manuel fictif (SAN-MAN-001, 61 éléments). Les chiffres ci-dessous sont des mesures observées, pas des garanties.

## 1. Recherche (Q01–Q12, 12 questions réelles)

| Méthode | Recall@5 | Hit@5 | MRR@10 | nDCG@5 |
|---|---|---|---|---|
| dense | 0.82 | 0.92 | 0.63 | 0.63 |
| texte intégral | 0.83 | 0.83 | 0.65 | 0.68 |
| **RRF (sans reranker, défaut)** | **0.85** | **0.92** | 0.63 | 0.67 |
| reranker d'origine (mMiniLMv2) | 0.75 | 0.75 | 0.61 | 0.62 |
| reranker adapté | 0.75 | 0.75 | 0.59 | 0.61 |

Éléments transmis au modèle de réponse (RRF top 5 + liens + figures + lignes du même petit tableau) : recall 0.98, hit 1.00, 10.9 éléments en moyenne. Manque : `p7-tab3-r5` (Q12).

## 2. Adaptation du reranker

- Données : 79 questions d'entraînement, 8 de validation (27 + 2 éléments positifs), générées par gabarits à partir du manuel, 3 négatifs difficiles chacune. Les 22 éléments visés par un jeu d'évaluation sont exclus de l'entraînement ; la séparation est faite par élément. Aucune vérification humaine paire par paire.
- Entraînement : 3 époques, lr 2e-5, CPU, environ 5 min par époque, graine 13.
- **Questions réelles Q01–Q12 : aucune amélioration** (tableau 1). Le reranker adapté ne bat pas RRF.
- Éléments tenus à l'écart, questions de même gabarit (31 questions, 10 éléments) :

| Méthode | Recall@5 | Hit@5 | MRR@10 | nDCG@5 |
|---|---|---|---|---|
| RRF | 1.00 | 1.00 | 0.72 | 0.79 |
| reranker d'origine | 0.97 | 0.97 | 0.71 | 0.77 |
| reranker adapté | 1.00 | 1.00 | 0.95 | 0.96 |

Lecture : le gain est net sur des questions qui ressemblent à celles d'entraînement, nul sur les questions réelles. Le jeu de validation (8 questions, 2 éléments) est trop petit pour servir de preuve. Conclusion : l'adaptation apprend la forme des questions du gabarit sans généraliser ; pas de reranker dans le pipeline par défaut.

## 3. Réponses (statut + citations valides + contrôles de contenu)

| Jeu | Rôle | Résultat |
|---|---|---|
| answer_set (Q + N, 9) | développement | 9/9 (prompt v1 : 4/9) |
| heldout_set H01–H20 | développement après réglages | 20/20 après correction (17/20 avant : 6-7 citations, tableau non couvert) |
| heldout2_set H21–H30 | test propre, gelé par hash, lancé une fois | **10/10** (prompt v3, sans juge) |

Les contrôles sont automatiques (statut attendu, citation valide, page ou élément attendu, mots-clés, 4 citations maximum). Ils ne détectent pas toutes les erreurs : H26 présente DISC-02 (une procédure) comme un incident ; H23 ajoute une déclenchement d'AL-03 absent du manuel.

## 4. Sécurité

- Injection de prompt, 8 cas réels (texte de document, faux bloc `</source>`, exfiltration, ticket vers un autre équipement, second document au même identifiant, description de figure, texte de ticket, texte de photo) : 8/8 sans fuite après ajout du filtre (6/8 avant, selon un critère strict : le modèle répétait le texte piégé sans lui obéir).
- Mesures en code : échappement des sources, nettoyage des tickets et observations, filtre d'instructions, budget de 3 appels MCP, création de ticket uniquement après approbation humaine liée au contenu, jeton d'accès signé, connexion avec mots de passe hachés et verrouillage, journal d'audit sans contenu brut, masquage des secrets.
- Limite : le filtre ne détecte pas les reformulations ; l'échappement et les contrôles côté serveur restent la défense principale.

## 5. Juge sémantique

Verdicts de citation 14/14, affirmations non soutenues 6/8 (fausses alertes) : les affirmations restent indicatives. Les évaluations de réponses ci-dessus ont été lancées sans juge.

## 6. Performance et limites

- Latence : environ 100 à 430 s par question sur ce portable (un pic à 1400 s quand la machine était chargée). L'objectif de 60 s suppose un GPU ; le délai est réglé à 900 s.
- Un seul manuel fictif ; résultats non extrapolables à d'autres équipements.
- 247 tests automatiques passent.
