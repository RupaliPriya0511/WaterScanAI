# Estrutura do projeto

<pre>📂 WATER_SCAN_AI                                       ✅ (Diretório raiz do projeto)</pre>
<pre>├── 📂 .github/workflows                               ✅ (Workflows de CI/CD com GitHub Actions)</pre>
<pre>│    ├── quality-check.yml                             📌 (Pipeline de checagem de qualidade de código)</pre>
<pre>├── 📂 data                                            ✅ (Dados utilizados ou gerados pelo projeto)</pre>
<pre>│    ├── water_potability.csv                          📌 (Dados de entrada)</pre>
<pre>├── 📂 docs                                            ✅ (Documentação do projeto gerada com MkDocs)
<pre>│    ├── 📂 assets/images                              📌 (Imagens da documentação técnica)</pre>
<pre>│    │    ├── 📂 crisp_dm                              📌 (Imagens das etapas do CRISP-DM)</pre>
<pre>│    │    │    ├── 2.2.1 - Visão geral do dataset.png</pre>
<pre>│    │    │    ├── 2.2.2 - Verificando tipos e valores ausentes.png</pre>
<pre>│    │    │    ├── 2.2.3 - Visualização de valores ausentes.png</pre>
<pre>│    │    │    ├── 2.2.4 - Estatísticas Descritivas.png</pre>
<pre>│    │    │    ├── 2.2.5 - Distribuição da variável alvo.png</pre>
<pre>│    │    │    ├── 2.2.6 - Proporção percentual da classe alvo.png</pre>
<pre>│    │    │    ├── 2.2.7 - Histogramas para entender a distribuição das variáveis.png</pre>
<pre>│    │    │    ├── 2.2.8 - Boxplots para detectar outliers.png</pre>
<pre>│    │    │    ├── 2.2.9 - Mapa de correlação entre variáveis.png</pre>
<pre>│    │    │    ├── 2.2.10 - KDE plots (densidade) separados por classe.png</pre>
<pre>│    │    │    ├── 5.1 - Avaliação dos modelos.png</pre>
<pre>│    │    │    ├── crisp_dm_introduction.png</pre>
<pre>│    │    ├── minio_configuration_access.png</pre>
<pre>│    │    ├── minio_configuration_buckets_part_1.png</pre>
<pre>│    │    ├── minio_configuration_buckets_part_2.png</pre>
<pre>│    ├── 📄 changelog.md                               📌 (Histórico de alterações) </pre>
<pre>│    ├── 📄 contributing.md                            📌 (Guia de contribuição) </pre>
<pre>│    ├── 📄 index.md                                   📌 (Página principal da documentação) </pre>
<pre>│    ├── 📄 crisp_dm_stages.md                         📌 (Metodologia do projeto com CRISP-DM) </pre>
<pre>│    ├── 📄 installation.md                            📌 (Guia de instalação) </pre>
<pre>│    ├── 📄 usage.md                                   📌 (Como usar o projeto) </pre>
<pre>│    ├── 📄 project_structure.md                       📌 (Estrutura do projeto) </pre>
<pre>│    ├── 📄 modules_index.md                           📌 (Índice dos módulos) </pre>
<pre>│    ├── 📄 module_1.md                                📌 (Módulo 1: water_scan_main.py) </pre>
<pre>│    ├── 📄 module_2.md                                📌 (Módulo 2: data_pipeline.py) </pre>
<pre>│    ├── 📄 module_3.md                                📌 (Módulo 3: mlflow_logger.py) </pre>
<pre>│    ├── 📄 module_4.md                                📌 (Módulo 4: model_registry.py) </pre>
<pre>│    ├── 📄 module_5.md                                📌 (Módulo 5: model_trainer.py) </pre>
<pre>│    ├── 📄 module_6.md                                📌 (Módulo 6: trainer_factory.py) </pre>
<pre>├── 📂 mlflow-minio-setup                              ✅ (Scripts e configs do MLflow com MinIO)</pre>
<pre>│    ├── docker-compose.yml                            📌 (Arquivo de configuração docker-compose)</pre>
<pre>├── 📂 notebooks                                       ✅ (Notebooks interativos do projeto)</pre>
<pre>│    ├── crisp_dm_stages.ipynb                         📌 (Notebook da metodologia CRISP-DM)</pre>
<pre>├── 📂 src                                             ✅ (Módulos principais em Python do projeto)</pre>
<pre>│    ├── __init__.py </pre>
<pre>│    ├── data_pipeline.py                              📌 (Pipeline de pré-processamento dos dados)</pre>
<pre>│    ├── mlflow_logger.py                              📌 (Logger para integração com MLflow)</pre>
<pre>│    ├── model_registry.py                             📌 (Gerenciamento do registro de modelos)</pre>
<pre>│    ├── model_trainer.py                              📌 (Funções de treino do modelo)</pre>
<pre>│    ├── trainer_factory.py                            📌 (Factory para seleção de algoritmos de treino)</pre>
<pre>│    ├── water_scan_main.py                            📌 (Script principal de execução do projeto)</pre>
<pre>├── 📂 tests                                           ✅ (Pasta de testes)</pre>
<pre>│    ├── __init__.py </pre>
<pre>│    ├── conftest.py                                   📌 Fixtures reutilizáveis (ex: dados simulados)</pre>
<pre>│    ├── test_data_pipeline.py                         📌 Testes para pipeline de dados</pre>
<pre>│    ├── test_model_trainer.py                         📌 Testes para treino com RandomForest + Optuna</pre>
<pre>│    ├── test_trainer_factory.py                       📌 Testes da fábrica de modelos</pre>
<pre>├── .gitignore                                         📌 (Arquivos e pastas ignorados pelo Git)</pre>
<pre>├── .pre-commit-config.yaml                            ✅ (Configuração dos hooks de pré-commit)</pre>
<pre>├── .pytest.ini                                        ✅ (Configuração da ferramenta bump2version)</pre>
<pre>├── .python-version                                    📌 (Versão específica do Python utilizada)</pre>
<pre>├── bumpversion.cfg                                    ✅ (Configuração da ferramenta bump2version)</pre>
<pre>├── Makefile                                           ✅ (Comandos de automação do projeto)</pre>
<pre>├── mkdocs.yml                                         ✅ (Arquivo de configuração do MkDocs)</pre>
<pre>├── pyproject.toml                                     ✅ (Gerenciamento de pacotes e build do projeto)</pre>
<pre>├── README.md                                          📌 (Resumo e instruções principais do projeto)</pre>

[⬅ Voltar para a Página Inicial](index.md)
