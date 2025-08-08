# Utilização do projeto

Este projeto contém automações via **Makefile** para facilitar a execução das principais tarefas. Abaixo estão os comandos para rodar o scraper, verificar a qualidade do código, testar e atualizar a documentação.

---

## 🔹 **Configurando o ambiente com Poetry**
Antes de executar qualquer comando do projeto, é **altamente recomendado** configurar corretamente o ambiente virtual do Poetry. Isso garante que todas as dependências sejam instaladas e gerenciadas corretamente dentro do projeto.

## 🔹 **Criar o ambiente virtual dentro do projeto**

O **Poetry**, por padrão, cria o ambiente virtual fora do diretório do projeto. Para manter o ambiente virtual dentro do repositório, execute:

`poetry config virtualenvs.in-project true`

📌 Observações: <br>
➡ Isso garante que o ambiente virtual seja criado dentro da pasta .venv/, facilitando o gerenciamento. <br>
➡ Útil para manter ambientes isolados para cada projeto. <br>
➡ Evita conflitos entre diferentes versões de dependências.

## 🔹 **Ativar o ambiente virtual**

Para ativar o ambiente virtual e entrar no shell do Poetry, execute:

`poetry shell`

---

## 🔹 **Executando o classificador Water Scan AI**

Para executar o classificador Water Scan AI, execute:

`make run`

ou diretamente via poetry:

`poetry install`

`poetry run python src/water_scan_main.py`

📌 Observações: <br>
➡ Esse comando é responsável por rodar o carregamento, pré-processamento, treino, logging no MLflow e registro do modelo.
➡ Ele garante que todas as dependências estejam instaladas antes da execução.

---

## 🔹 Verificando a qualidade do código

Para rodar os checks de qualidade de código com pre-commit, execute:

`make quality`

Esse comando executa:

* Black (formatação automática do código)
* Isort (organização de imports)
* Flake8 (análise de código)
* Ruff (linter otimizado)
* Pre-commit hooks para evitar commits quebrados

Se quiser rodar manualmente:

`poetry run pre-commit run --all-files`

📌 Observações: <br>
➡ Executar make quality antes de um commit evita problemas de formatação e código ruim. <br>
➡ Ajuda a manter um padrão de código uniforme no projeto. <br>
➡ Evita falhas no pipeline de CI/CD ao antecipar erros.

---

## 🔹 Rodando a documentação MkDocs

Para visualizar a documentação localmente:

`make doc`

ou diretamente via poetry:

`poetry run mkdocs serve`

Agora, acesse `http://127.0.0.1:8000/` no navegador.

📌 Observações: <br>
➡ Útil para pré-visualizar a documentação antes de publicar. <br>
➡ Mantém a documentação sempre acessível para a equipe. <br>
➡ Evita erros de formatação e links quebrados antes do deploy. <br>

---

## 🔹 Atualizando a documentação online (GitHub Pages)

Após fazer alterações na documentação, você pode publicá-la online no GitHub Pages com o seguinte comando:

`poetry run mkdocs gh-deploy`

Isso fará o seguinte: <br>
1️⃣ Constrói a documentação e converte os arquivos Markdown (.md) para HTML. <br>
2️⃣ Cria um novo commit no branch gh-pages com a versão mais recente da documentação. <br>
3️⃣ Atualiza a página pública do projeto, disponível no GitHub Pages. <br>

Caso o projeto esteja configurado corretamente, a documentação estará acessível em:

`https://tralencar.github.io/water_scan_ai/`

---

## 🔹 Atualizando a versão do projeto (bump2version)

Caso queira incrementar a versão do projeto, use:

`poetry run bump2version patch`   # Para mudanças pequenas <br>
`poetry run bump2version minor`   # Para mudanças intermediárias <br>
`poetry run bump2version major`   # Para grandes atualizações <br>

Isso atualizará automaticamente a versão do projeto no `pyproject.toml`.

📌 Observações: <br>
➡ Usado para manter controle de versões conforme o projeto evolui. <br>
➡ Importante para equipes que seguem versionamento semântico (semver). <br>
➡ Garante rastreabilidade em mudanças do código.

---

## 🔹 Executando os testes (pytest)

Para rodar os testes unitários e verificar a cobertura de código, execute:

`make test`

Esse comando:

* Instala dependências de desenvolvimento
* Roda `pytest` com cobertura mínima exigida de 27%
* Exibe relatório de cobertura

📌 Observações: <br>
➡ Evita que código quebrado vá para produção. <br>
➡ Garante funcionalidade correta antes de novas features. <br>
➡ A cobertura mínima de 8% pode ser ajustada conforme novos testes forem adicionados. Atualização precisa ser realizada no arquivo `Makefile`.

---

## 🔹 Executando o lock do Poetry

Se precisar atualizar o `poetry.lock`, execute:

`make lock`

ou diretamente via poetry:

`poetry lock`

📌 Observações: <br>
➡ Útil ao adicionar ou atualizar pacotes no `pyproject.toml`. <br>
➡ Garante que todas as dependências estão corretamente travadas. <br>
➡ Evita conflitos ao trabalhar em times.

---

## 🔹 Gerenciando o MLflow com Docker Compose

Este projeto utiliza Docker Compose para rodar os serviços do MLflow Tracking e MinIO de forma automatizada. <br>

## 🔧 Build dos containers:

`make build`

📌 Observação: <br>
➡ Faz o build e sobe os serviços definidos em mlflow-minio-setup/docker-compose.yml em segundo plano. <br>

## ⛔ Finalizar os serviços:

`make end`

📌 Observação: <br>
➡ Encerra os containers em execução, como MLflow e MinIO. <br>

## 🧹 Limpar todos os containers Docker:

`make clear_all`

📌 Observações: <br>
➡ Força a remoção de todos os containers parados ou em execução. <br>
➡ ⚠ Use com cautela, pois remove todos os containers locais, inclusive de outros projetos. <br>

---


[⬅ Voltar para a Página Inicial](index.md)
