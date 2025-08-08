# Arxiv Scraping

💧 **Water Scan AI** é um projeto de Machine Learning que classifica a potabilidade da água utilizando técnicas de pré-processamento, balanceamento de classes, otimização de hiperparâmetros e versionamento de modelos com MLflow.

- **Nome do Projeto**: `water_scan_ai`
- **Autor**: `tralencar`
- **version** = "1.0.1"
- **Licença**: `MIT`
- **Palavras-chave**: `quality`, `water`
- **Fonte dos dados**: [Dataset (Water Quality)](https://www.kaggle.com/datasets/adityakadiwal/water-potability/data) do Kaggle.

## 🔹 Recursos

✅ Linguagem de programação: `Python` <br>
✅ Estruturado com `Padrão Factory Method` para criação de treinadores <br>
✅ Uso do `Padrão Facade` no módulo de logging com MLflow (MLFlowLogger) <br>
✅ Uso do `Padrão Singleton` para o gerenciamento de registros no MLflow Registry <br>
✅ Otimização de hiperparâmetros com `Optuna` <br>
✅ Balanceamento de classes com `SMOTE` (imblearn) <br>
✅ Logging e tracking de experimentos com `MLflow` <br>
✅ Registro e versionamento de modelos com `MLflow Model Registry` <br>
✅ Visualização de métricas e artefatos com `matplotlib` e `MLflow` <br>
✅ Avaliação com métricas de `scikit-learn` <br>
✅ Suporte a modelos `Random Forest`, com estrutura pronta para XGBoost e LightGBM <br>
✅ Qualidade de código com `Pre-commit`, `Ruff`, `Black`, `Flake8`, `Isort` <br>
✅ Automação de tarefas com `Makefile` <br>
✅ Controle de versão semântico com `bump2version` <br>
✅ Testes automatizados com `Pytest` + `Pytest-Cov` <br>
✅ Documentação gerada automaticamente com `MkDocs` + `MkDocs Material` <br>
✅ Formatação e linting automáticos com `Ruff`, `Black` e `Isort` <br>
✅ Suporte a hooks Git para validação de código com `Pre-commit` <br>
✅ Código organizado com o `Padrão Singleton` para gerenciar o registro de modelos <br>
✅ Estrutura modular e reutilizável com `Poetry` para dependências <br>
✅ **Integração Contínua (CI)** com `GitHub Actions` para validação de código e qualidade com as seguintes etapas: <br>
🔹 - Automatiza a execução de verificações de qualidade a cada `push` ou `pull request` na branch `main`. <br>
🔹 - Configuração do ambiente `Python` com `Poetry`. <br>
🔹 - Instalação automática de dependências de desenvolvimento. <br>
🔹 - Execução da regra `make quality` para garantir a padronização do código. <br>

## 🔹 Estrutura da Documentação
- **[Instalação](installation.md)**: Como configurar o ambiente.
- **[Uso do projeto](usage.md)**: Como rodar o scraper.
- **[Estrutura do projeto](project_structure.md)**: Explicação dos arquivos.
- **[Metodologia utilizada (CRISP-DM)](crisp_dm_stages.md)**: Metodologia CRISP-DM utilizada no projeto.
- **[Módulos do projeto](modules_index.md)**: Referência técnica.
- **[Contribuição](contributing.md)**: Como contribuir com o projeto.
- **[Testes](tests.md)**: Testes utilizados no projeto.
- **[Histórico das alterações](changelog.md)**: Histórico de versões.
