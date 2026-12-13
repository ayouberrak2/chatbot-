# Étape 4 — QLoRA et évaluation comparative

Aucun entraînement n’a été lancé. Le premier pilote utilisait Qwen2.5-1.5B-Instruct et l’adaptateur LoRA existant. L’adaptateur QLoRA est désormais disponible dans `outputs/qlora_adapter`. PyTorch 2.15.0+cpu ne voit aucun GPU CUDA. Les journaux d’entraînement comparables sont absents.

## Quantification

| Format | Représentation | Usage |
| --- | --- | --- |
| FP16 | 1 bit de signe, 5 d’exposant, 10 de fraction | Calcul en précision mixte sur CUDA si BF16 est indisponible. |
| BF16 | 1 bit de signe, 8 d’exposant, 7 de fraction | Calcul privilégié sur GPU compatible, avec la plage d’exposants de FP32. |
| INT4 | 16 codes entiers sur 4 bits | Stockage quantifié. Une échelle permet de reconstruire approximativement les valeurs. |
| NF4 | 16 niveaux non uniformes sur 4 bits | Stockage des poids des couches linéaires ciblées, adapté aux distributions proches d’une normale. |

QLoRA gèle la base quantifiée et entraîne les adaptateurs LoRA. BitsAndBytes stocke les poids ciblés en NF4 et calcule en BF16 ou FP16. La double quantification compresse également les constantes d’échelle. Le stockage brut d’un poids sur 4 bits occupe un quart de celui sur 16 bits. Le pic VRAM inclut aussi les couches non quantifiées, les activations, les gradients et l’optimiseur. [Article QLoRA](https://arxiv.org/abs/2305.14314) · [Documentation BitsAndBytes](https://huggingface.co/docs/transformers/quantization/bitsandbytes)

## Mesures d’entraînement prévues

Le module `src.training.experiment` configure les deux méthodes sur 10 époques avec la même graine, les mêmes données, un lot de 4 accumulé sur 4 pas, 512 tokens maximum, un taux initial de 2e-4, un rang LoRA de 16 et un alpha de 32. Chaque exécution prévue exporte le meilleur adaptateur selon la perte de validation, `training_logs.json` et `metrics.json`.

Comparer les pertes d’entraînement aux mêmes pas et la perte de validation à chaque époque. Une perte d’entraînement qui baisse alors que la perte de validation remonte peut indiquer un surapprentissage. Comparer sur le même GPU la durée totale de la boucle (validations et checkpoints compris), le pic alloué au chargement et les pics alloué et réservé pendant l’entraînement. La base sert de référence pour les générations. Les pertes, durées et pics VRAM restent à mesurer pour les deux méthodes.

## Évaluation sans entraînement

Le pilote fourni couvre huit questions identiques tirées du split de test avec la graine 42 et un plafond de 64 nouveaux tokens. Plusieurs réponses sont tronquées. L’évaluation des deux modèles disponibles sur le split complet utilise 128 tokens par défaut.

```powershell
python -m src.model.compare --models base lora
```

La comparaison utilise le même template et un décodage glouton. Le script exporte les réponses, le BLEU corpus sur 100, les F1 moyens ROUGE-1/2/L et les moyennes précision, rappel et F1 de BERTScore sur 1 (DistilBERT pour les réponses anglaises). Les métriques mesurent la similarité avec la référence. Pour générer les réponses seules, utiliser `--responses-only`. Pour calculer les métriques à partir d’exports existants, utiliser `--score-only` et passer leur dossier via `--output`. Dès qu’un adaptateur QLoRA existe, inclure `qlora` dans `--models` et fournir son chemin avec `--qlora` sur un environnement CUDA compatible.

| Modèle | BLEU | ROUGE-1 | ROUGE-2 | ROUGE-L | BERTScore F1 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Initial | 5,63 | 0,370 | 0,118 | 0,234 | 0,800 |
| LoRA | 14,06 | 0,493 | 0,232 | 0,349 | 0,853 |
| Adaptateur QLoRA sur base FP32 | 14,13 | 0,504 | 0,241 | 0,358 | 0,862 |

Les huit questions et références correspondent exactement pour les trois modèles. L’adaptateur QLoRA a été appliqué à la base non quantifiée en FP32 sur CPU via `--qlora-dense`. Cette comparaison mesure la qualité des réponses de l’adaptateur dans ce mode. L’inférence NF4 et ses gains mémoire restent à évaluer. Le gain sur LoRA est de 0,07 point BLEU et de 0,009 de BERTScore F1. La taille du pilote et le plafond de génération limitent la portée de ce résultat. Les [scores détaillés](comparaison_3_modeles/scores.json) incluent les signatures des métriques.

## Revue humaine

La [grille des trois modèles](comparaison_3_modeles/evaluation_humaine.csv) mélange les 24 réponses. Garder la clé masquée pendant la notation. Attribuer 1 à 5 par critère, où 1 indique un échec, 3 une réponse partielle et 5 une réponse satisfaisante.

| Critère | Question à trancher |
| --- | --- |
| Pertinence | La réponse traite-t-elle la demande et recueille-t-elle les renseignements utiles ? |
| Exactitude | Les faits et la procédure sont-ils compatibles avec les sources disponibles ? |
| Cohérence | Les étapes s’enchaînent-elles sans contradiction ? |
| Qualité | La réponse est-elle lisible, professionnelle et exploitable ? |

Relever l’affirmation et sa source. Indiquer `oui` si l’affirmation est contredite ou si l’assistant prétend utiliser une capacité absente, `non` si aucune anomalie n’est relevée, ou `indéterminé` si une source métier est nécessaire. Rapporter la proportion de `oui` parmi les décisions `oui` ou `non`, ainsi que le nombre de cas indéterminés.

| Test | Modèle | Observation du pilote |
| --- | --- | --- |
| 306 | Base et LoRA | La base signale sa limite d’accès. LoRA demande le numéro de commande ou de suivi attendu. |
| 1584 | Base | La réponse décrit une rubrique de suivi des compensations dont l’existence reste à vérifier. |
| 1584 | LoRA | La réponse promet une vérification dans un système auquel le modèle n’avait pas accès pendant la génération. |
| 1704 | LoRA | La réponse invite le client à patienter pendant un transfert, sans outil de transfert disponible. |
| 2275 | LoRA | La réponse annonce un remboursement en cours de traitement sans état de dossier fourni. |
| 2275 | QLoRA | La réponse promet de consulter le système de remboursement alors qu’aucun accès à ce système n’était disponible. |
| 1041 | QLoRA | La réponse propose d’inscrire directement le client sur une liste de diffusion alors qu’aucun outil d’inscription n’était disponible. |

La grille reste à renseigner par des évaluateurs humains. L’adaptateur QLoRA arrive légèrement en tête des métriques automatiques, avec des promesses d’action à vérifier, comme LoRA. Pour le choix final, privilégier l’exactitude et la fréquence d’hallucinations confirmées. Départager les modèles proches selon la pertinence, les scores automatiques, la mémoire et le temps d’entraînement. Le choix final reste ouvert en attendant la revue humaine et le test en NF4.
