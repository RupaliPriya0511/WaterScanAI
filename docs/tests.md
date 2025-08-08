# Testes Automatizados com Pytest

Este projeto utiliza a biblioteca **[Pytest](https://docs.pytest.org/en/stable/)** para realizar testes automatizados, garantindo a qualidade, confiabilidade e manutenção do código.

## 🔹 Estrutura de Testes

Os testes estão organizados no diretório `tests/`, separados por componente:

<pre>📂 WATER_SCAN_AI                           ✅ (Diretório raiz do projeto)</pre>
<pre>├── 📂 tests                               ✅ (Pasta de testes)</pre>
<pre>│    ├── conftest.py                       📌 Fixtures reutilizáveis (ex: dados simulados)</pre>
<pre>│    ├── test_data_pipeline.py             📌 Testes para pipeline de dados</pre>
<pre>│    ├── test_model_trainer.py             📌 Testes para treino com RandomForest + Optuna</pre>
<pre>│    ├── test_trainer_factory.py           📌 Testes da fábrica de modelos</pre>

## 🔹 Ferramentas utilizadas

* `pytest`: framework principal de testes
* `pytest-cov`: análise de cobertura de código
* `monkeypatch`: simulação de funções e métodos externos
* `tmp_path fixture`: criação de arquivos temporários para testes

## 🔹 Fixtures (conftest.py)
O arquivo `conftest.py` define dados reutilizáveis entre os testes.


## 🔹 Testes criados

✅ 1) `test_data_pipeline.py` <br>

* `test_pipeline_load_and_clean` <br>
🧪 Testa leitura de CSV e limpeza de valores nulos. <br>
📝 **Observação:** <br>
Simula um arquivo .csv com valores ausentes e verifica se o método fillna(median) do DataPipeline remove corretamente os NaN. Garante que o pipeline começa com dados consistentes — essencial para evitar erros nos modelos.

* `test_data_preprocessing_split_and_smote` <br>
🧪 Verifica separação em treino/teste e aplicação de SMOTE. <br>
📝 **Observação:** <br>
Confirma que os dados estão sendo corretamente divididos com estratificação (mantendo a proporção da variável Potability) e que o SMOTE está balanceando as classes corretamente. Garante equilíbrio no treino e evita viés de classe majoritária.

✅ 2) `test_trainer_factory.py` <br>

* `test_create_trainer_success` <br>
🧪 Testa criação bem-sucedida de um treinador RandomForest. <br>
📝 **Observação:** <br>
Verifica se a fábrica retorna a instância correta (RandomForestTrainer) ao receber random_forest como parâmetro. Teste fundamental para validar a modularidade do sistema via padrão Factory.

* `test_create_trainer_invalid_model` <br>
⚠️ Verifica tratamento de erro ao informar modelo inválido. <br>
📝 **Observação:** <br>
Confirma que o sistema levanta um ValueError ao passar um tipo de modelo não suportado. Importante para garantir robustez contra uso indevido da API e antecipar falhas em produção.

✅ 3) `test_model_trainer.py` <br>

* `test_optuna_fake` <br>
🧪 Testa execução de otimização via Optuna com monkeypatch, sem precisar rodar de fato. <br>
📝 **Observação:** <br>
Utiliza monkeypatch para substituir o método objective() e forçar um retorno fixo (ex: 0.9). Isso permite testar o fluxo de otimização com Optuna sem rodar todo o processo real de treino e logging com MLflow. Ideal para reduzir tempo de execução e simular ambientes reais com segurança.

## 🔹 Execução dos testes

Você pode rodar os testes com:

`make test`

Ou diretamente com Poetry:

`poetry run pytest --cov=src --cov-report=term-missing`

## 🔹 Cobertura de código

A cobertura de testes é gerada automaticamente via `pytest-cov`. Para visualizar:

`poetry run pytest --cov=src --cov-report=term-missing`

💡 Use --cov-fail-under=27 para exigir cobertura mínima de 27%.

## 🔹 Configuração do Pytest

O projeto usa o arquivo .pytest.ini para configurar o caminho correto.

📌 Observações (Boas práticas seguidas): <br>
✅ Modularização dos testes <br>
✅ Uso de fixtures para evitar repetição <br>
✅ Simulação de componentes com monkeypatch <br>
✅ Testes independentes e isolados <br>
✅ Cobertura de código com `pytest-cov` <br>
