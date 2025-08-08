# 📚 Referência Técnica dos Módulos

## 🔹 **[water_scan_main.py](module_1.md)**
Script principal que orquestra todo o pipeline:
- Inicializa experimento no MLflow
- Carrega e trata os dados
- Cria treinador via `TrainerFactory`
- Otimiza hiperparâmetros com Optuna
- Salva modelo no MLflow
- Realiza registro no Model Registry (produção)

## 🔹 **[data_pipeline.py](module_2.md)**
Contém duas classes principais:

### DataPipeline
Responsável por:
- Carregar o dataset CSV
- Tratar valores ausentes

### DataPreprocessor
Responsável por:
- Divisão treino/teste com `train_test_split`
- Balanceamento dos dados com SMOTE

## 🔹 **[mlflow_logger.py](module_3.md)**
Facade que encapsula funções de logging no MLflow:
- Setup de experimentos
- Logging de artefatos:
  - classification_report
  - confusion_matrix
  - feature_importance

## 🔹 **[model_registry.py](module_4.md)**
Utiliza o padrão Singleton para registrar modelos no MLflow Registry:
- Registrar URI do modelo
- Adicionar descrição e transicionar para produção
- Arquivar versões anteriores

## 🔹 **[model_trainer.py](module_5.md)**
Classe principal: `RandomForestTrainer`

Funções:
- Otimiza hiperparâmetros com Optuna
- Logging no MLflow (params, métricas, modelo)
- Logging de artefatos (report, matriz, importância)
- Salva melhor modelo com logging completo

## 🔹 **[trainer_factory.py](module_6.md)**
Implementa o padrão Factory para instanciar treinadores.
Atualmente implementado:
- "random_forest": retorna instância de `RandomForestTrainer`

[⬅ Voltar para a Página Inicial](index.md)
