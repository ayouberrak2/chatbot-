# Étape 5 — vLLM et application d’assistance

L’adaptateur QLoRA est le candidat retenu pour le déploiement, après sa légère avance à l’étape 4. Le protocole compare les deux moteurs avec le même adaptateur et la même base Qwen2.5-1.5B-Instruct, dans la même précision. Aucun entraînement n’est nécessaire.

## KV cache, PagedAttention et Continuous Batching

- **KV cache.** Chaque couche d’attention mémorise les clés et les valeurs des tokens déjà traités. Au décodage, le modèle réutilise ce cache et calcule les nouvelles clés et valeurs pour le token courant. Le cache grandit avec le nombre de tokens conservés pour les requêtes actives.
- **PagedAttention.** vLLM alloue le cache par blocs et associe les blocs logiques d’une séquence à des emplacements physiques. Cela réduit la fragmentation et la place réservée inutilement aux séquences courtes. [Article PagedAttention](https://arxiv.org/abs/2309.06180)
- **Continuous Batching.** Le planificateur peut admettre de nouvelles requêtes entre deux itérations de génération et libérer les créneaux des requêtes terminées. Cela améliore surtout l’utilisation du moteur sous charge. Le TTFT varie aussi avec la file d’attente et le temps de traitement du prompt. [Planificateur vLLM](https://docs.vllm.ai/en/stable/api/vllm/config/scheduler/)

## API et application

Depuis la racine du projet, sur Linux ou WSL avec une installation vLLM GPU opérationnelle, lancer le modèle sous l’identifiant `support`. Le script écoute sur `127.0.0.1:8000` et charge l’adaptateur existant. Le type par défaut est BF16. Utiliser `DTYPE=float16` si le GPU ne prend pas en charge BF16. Le cache de préfixes entre requêtes est désactivé pour le benchmark. [Installation GPU](https://docs.vllm.ai/en/latest/getting_started/installation/gpu/) · [Adaptateurs vLLM](https://docs.vllm.ai/en/latest/features/lora/)

```bash
CUDA_VISIBLE_DEVICES=0 bash scripts/serve_vllm.sh
curl -fsS http://127.0.0.1:8000/v1/models
curl -fsSN http://127.0.0.1:8000/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"support","messages":[{"role":"user","content":"How can I track my order?"}],"temperature":0,"max_tokens":64,"stream":true}'
```

Dans l’environnement Python du projet, installer `streamlit`, `requests` et `python-dotenv`, puis exécuter `python -m streamlit run app.py --server.address 127.0.0.1`. L’application affiche les réponses en continu et conserve l’historique de la session. Les variables `CHATBOT_API_URL`, `CHATBOT_MODEL` et `CHATBOT_API_KEY` configurent l’API, le modèle et l’authentification éventuelle.

## Comparer les deux moteurs

Utiliser le même GPU physique, les mêmes versions de poids et la même précision. Exécuter un seul serveur à la fois. Pour la référence, installer les dépendances du projet, PyTorch CUDA, PEFT, Accelerate, FastAPI et Uvicorn. Le serveur choisit BF16 si le GPU le prend en charge ou FP16 sinon. Sa file d’attente laisse passer une génération à la fois.

```bash
CUDA_VISIBLE_DEVICES=0 python -m src.model.serve_transformers
```

Le client utilise `requests`, `datasets` et `nvidia-ml-py`. Depuis un second terminal, lancer les campagnes Transformers, arrêter ce serveur, puis démarrer vLLM et rejouer les campagnes.

```bash
for c in 1 8; do
  python -m src.model.benchmark_serving --url http://127.0.0.1:8001/v1 \
    --concurrency "$c" --gpu-index 0 --output "artifacts/step5/transformers-c$c.json"
done

for c in 1 8; do
  python -m src.model.benchmark_serving --url http://127.0.0.1:8000/v1 \
    --concurrency "$c" --gpu-index 0 --output "artifacts/step5/vllm-c$c.json"
done
```

Le client réutilise 64 questions issues du split de test, limite les réponses à 128 tokens et lance deux requêtes d’échauffement hors mesure. Le benchmark tire le même ensemble ordonné à chaque exécution.

| Mesure | Définition |
| --- | --- |
| Latence p50 et p95 | Envoi HTTP jusqu’au marqueur de fin du flux, file comprise. |
| TTFT p50 et p95 | Envoi HTTP jusqu’au premier fragment de texte visible. Le décodage peut regrouper plusieurs tokens. |
| Débit | Requêtes terminées et tokens de sortie par seconde sur toute la campagne chronométrée. |
| VRAM au repos et au pic | Mémoire totale du GPU après échauffement et maximum échantillonné toutes les 50 ms environ. Le relevé inclut le cache réservé par vLLM et toute autre allocation présente sur le GPU. |

Le poste Windows utilise PyTorch CPU. Ubuntu WSL est installé sans GPU NVIDIA détecté. La roue officielle vLLM 0.35.0 CPU a été installée dans un environnement temporaire, avec `libnuma` extraite localement. Le serveur a reconnu Qwen2 et la configuration de l’adaptateur, puis le processus moteur a échoué à l’initialisation avant que l’API soit disponible. La comparaison vLLM/Transformers et les mesures VRAM restent à réaliser sur un hôte compatible.

Le [test de fonctionnement Transformers sous Windows](transformers-cpu-smoke.json) a confirmé la génération et le comptage des tokens sur deux requêtes courtes sans échauffement. Ce contrôle de bout en bout utilise FP32 et ne constitue pas une mesure comparative. L’application a également passé un test de démarrage, d’affichage d’une réponse simulée et de réinitialisation de l’historique.
