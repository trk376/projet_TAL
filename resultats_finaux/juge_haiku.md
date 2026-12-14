# Juge Claude Code — échantillon de 04_generation

- Notes lues : 330/330
- Témoins volontairement mauvais rejetés : 30/30 (doit être ≈ 100 %, sinon les « pass » de Claude ne valent rien)
- Taux « pass » sur 300 réponses : Claude 8.7 %, juge 1 gemma-12B 29.3 %, juge 2 gemma-4B 86.3 %

| comparaison | n | accord | kappa | Claude pass / autre fail | Claude fail / autre pass |
|---|---|---|---|---|---|
| Claude vs juge 1 | 300 | 73.3 % | 0.19 | 9 | 71 |
| Claude vs juge 2 | 293 | 20.8 % | 0.01 | 2 | 230 |
| Claude vs humain | 0 | — | — | — | — |

| dimension | note moyenne Claude |
|---|---|
| pertinence | 3.06 |
| exactitude | 3.08 |
| completude | 2.62 |
| faisabilite | 2.89 |
| clarte | 3.97 |
| accord_reference | 2.35 |

**Taux « pass » selon Claude par configuration** (une réponse peut appartenir à plusieurs configurations ; petits effectifs : ordre de grandeur)

| configuration | n | pass Claude |
|---|---|---|
| guidee | 73 | 12.3 % |
| guidee + vérif | 73 | 12.3 % |
| best_of_n n=3 sélection=petit | 71 | 8.5 % |
| boucle max_iter=1 | 69 | 7.2 % |
| simple | 69 | 7.2 % |
| best_of_n n=3 sélection=gros | 66 | 9.1 % |
| boucle max_iter=2 | 66 | 6.1 % |
| best_of_n n=2 sélection=petit | 62 | 11.3 % |
| boucle max_iter=4 | 62 | 6.5 % |
| boucle max_iter=3 | 61 | 6.6 % |
| best_of_n n=2 sélection=gros | 59 | 8.5 % |

_kappa < 0,4 : accord faible. Si Claude et l'humain s'accordent mieux que gemma et l'humain, préférer Claude comme juge de référence._
