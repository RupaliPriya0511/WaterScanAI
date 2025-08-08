# 📚 Referência Técnica dos Módulos

## 🔹 1) `water_scan_main.py`
Script principal que orquestra todo o pipeline:
- Inicializa experimento no MLflow
- Carrega e trata os dados
- Cria treinador via `TrainerFactory`
- Otimiza hiperparâmetros com Optuna
- Salva modelo no MLflow
- Realiza registro no Model Registry (produção)

### ::: src.water_scan_main

[⬅ Voltar para a Página Inicial](index.md)
