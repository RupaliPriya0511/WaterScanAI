
# Instalação

## 🔹 Sobre o Projeto
💧 **Water Scan AI** é um projeto de Machine Learning que classifica a potabilidade da água utilizando técnicas de pré-processamento, balanceamento de classes, otimização de hiperparâmetros e versionamento de modelos com MLflow.

- **Nome do Projeto**: `water_scan_ai`
- **Autor**: `tralencar`
- **version** = "1.0.1"
- **Licença**: `MIT`
- **Palavras-chave**: `quality`, `water`
- **Fonte dos dados**: [Dataset (Water Quality)](https://www.kaggle.com/datasets/adityakadiwal/water-potability/data) do Kaggle.

---

## 🔹 Pré-requisitos

Antes de instalar o projeto, certifique-se de que seu ambiente atende aos seguintes requisitos:

- **Python** `>=3.9, <4.0`
- **Git** instalado
- **Poetry** para gerenciamento de dependências
- **Make** (`makefile` foi adicionado às dependências)

---

## 🔹 Instalando as Dependências

### **1️⃣ Clone o repositório**

`git clone https://github.com/tralencar/water_scan_ai.git`

`cd water_scan_ai`

---

### 2️⃣ Instale o Poetry (se ainda não tiver)

`pip install poetry`

---

### 3️⃣ Configure o Poetry para criar ambientes virtuais no diretório do projeto

`poetry config virtualenvs.in-project true`

📌 Observação:
* Isso criará a pasta `.venv/` dentro do projeto, facilitando o isolamento e a portabilidade do ambiente.

---

### 4️⃣ Ative o ambiente virtual

`poetry shell`

---

### 5️⃣ Instale as dependências

`poetry install`

📌 Observações: <br>

* Isso instalará todas as bibliotecas listadas no `pyproject.toml`, incluindo: <br>
* Scraping e processamento de dados: `pandas`, `seaborn` <br>
* Machine Learning e Otimização: `scikit-learn`, `xgboost`, `lightgbm`, `optuna`, `imblearn` <br>
* Rastreamento e versionamento de experimentos: `mlflow` <br>
* Notebooks interativos: `jupyter` <br>
* Qualidade e formatação de código: `black`, `isort`, `flake8`, `ruff`, `interrogate` <br>
* Testes: `pytest`, `pytest-cov` <br>
* Controle de versão: `bump2version` <br>
* Pré-commit: `pre-commit` <br>
* Documentação: `mkdocs`, `mkdocs-material`, `mkdocstrings-python`, `pymdown-extensions`, `mkdocs-bootstrap386`

---
### 🔹 Configuração do pre-commit

O pre-commit ajuda a manter a qualidade do código. Para ativá-lo, execute:

`poetry run pre-commit install`

📌 Observação: <br>

* Agora, todas as vezes que você fizer um commit, os hooks do `pre-commit` rodarão automaticamente.

---
### 🔹 Verificando a Instalação

Para garantir que tudo foi instalado corretamente, execute:

`poetry run python -c "import pandas; print('Instalação bem-sucedida!')"`

📌 Observação: <br>

* Se a mensagem **"Instalação bem-sucedida"** aparecer, tudo está configurado corretamente.

---

## 🔹 Configuração da integração MinIO + MLflow

Para garantir o versionamento dos modelos de forma segura, o projeto `Water Scan AI` utiliza o **MinIO** como **armazenamento de artefatos do MLflow**, simulando uma interface compatível com S3. A persistência dos modelos e metadados é realizada por: <br>

* MinIO (armazenamento S3-like para artefatos como modelos .pkl, .onnx, imagens, métricas, etc.) <br>
* PostgreSQL (backend store para logs, parâmetros e execuções) <br>

### 🔹 Criando a chave de acesso no MinIO

Acesse o painel do MinIO (localmente em `http://localhost:9001`) e crie uma nova chave de acesso no menu Access Keys. Abaixo está um exemplo da tela de acesso do MinIO e da configuração de variáveis de ambiente utilizadas:

![Configuração MinIO e MLflow](assets/images/minio_configuration_access.png)

⚠️ Certifique-se de que as variáveis de ambiente utilizadas `AWS_ACCESS_KEY_ID` e `AWS_SECRET_ACCESS_KEY` sejam as mesmas do `tracking_server` do `docker-compose.yml`.

---

### 🔹 Criando o bucket no MinIO

Após configurar as credenciais de acesso, é necessário criar um bucket no MinIO para armazenar os artefatos dos experimentos do MLflow (modelos, métricas, imagens, logs etc.).

#### Etapa 1: Clique em "Create Bucket"

Acesse a interface do MinIO, vá até o menu lateral Buckets e clique no botão Create Bucket, como destacado abaixo:

Siga os passos abaixo conforme a imagem: <br>

* Acesse o painel administrativo do MinIO no link local. <br>
* No menu lateral, clique em Buckets. <br>
* Clique no botão Create Bucket (conforme a seta na imagem abaixo). <br>
* Nomeie o bucket como mlflow (ou outro nome, mas lembre-se de manter consistente com o que for definido na variável `artifacts-destination` do `docker-compose.yml`).

![Criação do bucket no MinIO - Etapa 1](assets/images/minio_configuration_buckets_part_1.png)

#### Etapa 2: Preencha o nome do bucket

Nome sugerido: `mlflow`

![Criação do bucket no MinIO - Etapa 1](assets/images/minio_configuration_buckets_part_2.png)

📌 Observações (Regras importantes para o nome do bucket): <br>

* Deve estar em minúsculas <br>
* Sem espaços <br>
* Evite caracteres especiais <br>
* Nome simples como mlflow, experimentos, modelos, etc. <br>

⚠️ Certifique-se de que o nome do bucket coincida com o valor da variável `artifacts-destination` seja a mesma do `tracking_server` do `docker-compose.yml`.

✅ Agora o MLflow será capaz de armazenar e versionar os artefatos diretamente no bucket mlflow do MinIO!


[⬅ Voltar para a Página Inicial](index.md)
