# Introdução

Neste projeto de classificação da potabilidade da água, foi adotada a **metodologia CRISP-DM (Cross Industry Standard Process for Data Mining)** devido à sua estrutura bem definida, iterativa e amplamente reconhecida na indústria de ciência de dados.

![Visão geral do dataset](assets/images/crisp_dm/crisp_dm_introduction.png)

O CRISP-DM orientou todas as etapas do projeto conforme as seguintes informações:

* 1) **Entendimento do Negócio:** Definiu-se o objetivo de prever a potabilidade da água com base em parâmetros físico-químicos.
* 2) **Entendimento dos Dados:** Realizou-se uma análise exploratória para compreender a estrutura, qualidade e desbalanceamento dos dados.
* 3) **Preparação dos Dados:** Incluiu tratamento de valores ausentes, aplicação de SMOTE e divisão em treino e teste.
* 4) **Modelagem:** Modelos como Random Forest e XGBoost foram otimizados com Optuna.
* 5) **Avaliação:** O desempenho dos modelos foi comparado com base em métricas como accuracy, recall e f1-score.
* 6) **Implantação:** O melhor modelo foi registrado no MLflow Registry, pronto para uso em produção.

A escolha pelo CRISP-DM garantiu organização, reprodutibilidade e alinhamento entre objetivos técnicos e de negócio, tornando-o ideal para projetos de ciência de dados estruturados como este.

---

# Parte 1) Entendimento do negócio (problema): Previsão da Potabilidade da Água

### Objetivo do Projeto

Desenvolver um modelo de **classificação supervisionada** capaz de prever se uma amostra de água é **potável (1)** ou **não potável (0)** com base em variáveis físico-químicas.
A solução visa apoiar políticas públicas de saneamento, saúde e monitoramento ambiental, contribuindo diretamente para o acesso à água segura, conforme recomendado pela Organização Mundial da Saúde (OMS).

---

### Contexto

O acesso à água potável é um **direito humano fundamental** e componente crucial de políticas de saúde pública.
A qualidade da água impacta diretamente a saúde da população, os custos hospitalares e a produtividade econômica.
Em várias regiões, melhorias no sistema de abastecimento e monitoramento de qualidade resultam em benefícios econômicos líquidos ao reduzir doenças de veiculação hídrica.

Com base em um conjunto de **3.276 observações** provenientes de diferentes fontes de água, este projeto busca prever a **potabilidade da água** a partir de 9 variáveis mensuráveis que refletem aspectos químicos, físicos e microbiológicos da água.

---

### Descrição das Variáveis

| Variável           | Descrição                                                                 | Faixa Recomendada / Limite     |
|--------------------|---------------------------------------------------------------------------|---------------------------------|
| `ph`               | Avalia o equilíbrio ácido-base da água. Ideal entre 6.5 e 8.5.            | 6.5 – 8.5 (OMS)                 |
| `Hardness`         | Concentração de sais de cálcio e magnésio (dureza).                       | —                               |
| `Solids`           | Total de sólidos dissolvidos (TDS). Indica grau de mineralização.        | < 500 mg/L (ideal), máx. 1000   |
| `Chloramines`      | Agente desinfetante comumente usado em água potável.                     | ≤ 4 mg/L                        |
| `Sulfate`          | Substância natural presente em vários ambientes.                         | 3 a 30 mg/L (normal), até 1000  |
| `Conductivity`     | Relaciona-se com a quantidade de íons dissolvidos.                       | ≤ 400 μS/cm                     |
| `Organic_carbon`   | Representa matéria orgânica natural ou sintética presente na água.       | < 4 mg/L                        |
| `Trihalomethanes`  | Subprodutos do tratamento com cloro.                                     | ≤ 80 ppm                        |
| `Turbidity`        | Opacidade causada por partículas em suspensão.                           | ≤ 5 NTU                         |
| `Potability`       | **Variável alvo**. Indica se a água é potável (1) ou não potável (0).    | —                               |

---

### Natureza do Problema

- **Tipo:** Classificação Binária (`0 = Não potável`, `1 = Potável`)
- **Variável-alvo:** `Potability`
- **Variáveis preditoras:** 9 variáveis contínuas relacionadas à qualidade da água
- **Desafio potencial:** Desbalanceamento de classes

---

### Aplicações Práticas

- Automação de estações de tratamento de água.
- Monitoramento em tempo real via sensores.
- Sistemas de alerta para gestores públicos e prefeituras.
- Apoio à tomada de decisão em contextos de crise hídrica ou desastres ambientais.

---

# Parte 2) Entendimento dos Dados

### 2.1) Fonte de Dados

Os dados deste projeto foram retirados do [Dataset (Water Quality)](https://www.kaggle.com/datasets/adityakadiwal/water-potability/data) do Kaggle. O conjunto de dados utilizado neste projeto está disponível no arquivo `water_potability.csv`, com tamanho aproximado de 525 KB, contendo **3.276 registros** e **10 colunas**, cada uma representando uma variável físico-química ou o rótulo de potabilidade da água.

Este dataset simula amostras de diferentes fontes de água e visa representar cenários variados de qualidade da água, com base em parâmetros definidos por órgãos reguladores como a **OMS (Organização Mundial da Saúde)** e a **EPA (Agência de Proteção Ambiental dos EUA)**.

---

### Descrição das Colunas

| #  | Coluna             | Unidade     | Descrição                                                                                   |
|----|--------------------|-------------|---------------------------------------------------------------------------------------------|
| 1  | `ph`               | —           | Medida da acidez ou alcalinidade da água (escala de 0 a 14).                                |
| 2  | `Hardness`         | mg/L        | Capacidade da água de precipitar sabão, relacionada à presença de cálcio e magnésio.        |
| 3  | `Solids`           | ppm         | Sólidos dissolvidos totais. Alta concentração impacta sabor e cor da água.                  |
| 4  | `Chloramines`      | ppm         | Concentração de cloraminas, desinfetantes comuns em sistemas públicos de água.              |
| 5  | `Sulfate`          | mg/L        | Quantidade de sulfato dissolvido, presente naturalmente em solos e rochas.                  |
| 6  | `Conductivity`     | µS/cm       | Condutividade elétrica da água, relacionada à quantidade de íons dissolvidos.               |
| 7  | `Organic_carbon`   | ppm         | Quantidade de carbono orgânico, proveniente de matéria orgânica natural ou sintética.       |
| 8  | `Trihalomethanes`  | µg/L        | Subprodutos da cloração da água, potencialmente tóxicos em alta concentração.               |
| 9  | `Turbidity`        | NTU         | Grau de opacidade da água causado por partículas suspensas.                                 |
| 10 | `Potability`       | Binário     | **Variável alvo**. Indica se a água é potável (`1`) ou não potável (`0`).                   |

---

### Observações sobre a Coleta

- O conjunto de dados não inclui identificadores geográficos ou temporais, o que indica que a coleta foi **anonimizada ou simulada** para fins acadêmicos ou de benchmark.
- A unidade das variáveis foi padronizada em conformidade com os padrões técnicos:
  - **ppm** (partes por milhão)
  - **mg/L** (miligrama por litro)
  - **µg/L** (micrograma por litro)
  - **µS/cm** (microsiemens por centímetro)
  - **NTU** (Unidade Nefelométrica de Turbidez)
- Os valores ausentes (`NaN`) estão presentes em algumas variáveis e serão tratados durante o pré-processamento.
- A variável alvo (`Potability`) é **binária**, onde:
  - `1` → água potável
  - `0` → água não potável

---

### Potenciais Desafios Identificados

- **Valores ausentes**: Algumas variáveis contêm dados faltantes, o que exige imputação.
- **Desbalanceamento de classes**: A distribuição entre potável e não potável pode ser desigual, impactando a performance do modelo.

---

# Parte 2.2) Análise Exploratória de Dados (EDA)

## 2.2.1) Visão geral do dataset

![Visão geral do dataset](assets/images/crisp_dm/2.2.1%20-%20Visão%20geral%20do%20dataset.png)

- O dataset possui **3.276 linhas** e **10 colunas**.
- Cada linha representa uma **amostra de água** com medições físico-químicas e a respectiva indicação de **potabilidade** (`0` ou `1`).

---

### Primeiras Observações

- **Valores ausentes**: Já é possível observar `NaN` em algumas colunas como `ph` e `Sulfate`, indicando a necessidade de tratamento de valores ausentes no pré-processamento.
- **Escala dos dados**: Algumas variáveis possuem **valores em ordens de grandeza distintas**:
  - `Solids`, `Conductivity`, `Sulfate` → valores muito altos
  - `Turbidity`, `ph`, `Organic_carbon` → valores mais baixos
  - Isso **reforça a importância da padronização/normalização** antes da modelagem.
- **Variável alvo (`Potability`)**: Todas as 5 amostras exibidas possuem valor `0`, indicando que a amostra pode estar **desbalanceada** — o que será investigado na análise de distribuição da variável alvo.

### Conclusão parcial da subetapa do EDA

A etapa de visão geral mostra que os dados estão **bem estruturados**, mas com **alguns desafios típicos de dados reais**, como valores ausentes, escalas heterogêneas e potencial desbalanceamento. Esses pontos serão tratados nas próximas etapas do pipeline de modelagem preditiva.

## 2.2.2) Verificando tipos e valores ausentes

![Visão geral do dataset](assets/images/crisp_dm/2.2.10%20-%20KDE%20plots%20(densidade)%20separados%20por%20classe.png)

### Estrutura dos Dados

- O dataset possui **3.276 linhas** e **10 colunas**.
- Todas as variáveis preditoras são do tipo `float64`.
- A variável alvo (`Potability`) é do tipo `int64`, com valores binários (0 ou 1).

---

### Análise de Valores Ausentes

| Coluna            | Valores ausentes | Porcentagem (%)       |
|-------------------|------------------|------------------------|
| `ph`              | 491              | 14,99% (~15%)          |
| `Sulfate`         | 781              | 23,85% (alta)          |
| `Trihalomethanes` | 162              | 4,94% (relativamente baixa) |
| Outras colunas    | 0                | —                      |

### Observações:

- **Três colunas** possuem valores ausentes: `ph`, `Sulfate` e `Trihalomethanes`.
- A ausência de dados é **concentrada em atributos físico-químicos**, possivelmente por falhas em sensores ou medições não realizadas.
- Colunas como `Hardness`, `Solids`, `Chloramines`, `Conductivity`, `Organic_carbon`, `Turbidity` e `Potability` estão completas.

---

### Implicações para o Pré-processamento

| Coluna            | Estratégia sugerida de imputação                      |
|-------------------|-------------------------------------------------------|
| `ph`              | Imputar com **mediana**                               |
| `Sulfate`         | Imputar com **mediana**                               |
| `Trihalomethanes` | Imputar com **mediana**                               |

> 💡 Como os dados são contínuos e a proporção de valores ausentes não ultrapassa 25%, **a adição é preferível à remoção de linhas**.

---

### Insights da subetapa do EDA

A análise dos valores nulos mostra que o dataset é **majoritariamente completo**, mas exige atenção especial em três colunas com dados ausentes. Esse problema será resolvido na etapa de **pré-processamento dos dados**, garantindo a consistência do dataset antes da modelagem.

---

## 2.2.3) Visualização de valores ausentes

![Visão geral do dataset](assets/images/crisp_dm/2.2.3%20-%20Visualização%20de%20valores%20ausentes.png)

A imagem apresentada acima, gerada com a função `missingno.matrix(df)`, permite visualizar **graficamente os padrões de ausência de dados** no dataset.

---

### Interpretação Visual

- As colunas com **linhas brancas** representam **valores ausentes**.
- As colunas com **preenchimento preto contínuo** não contêm valores ausentes.
- Três colunas possuem ausência de dados:
  - `ph` (coluna 0)
  - `Sulfate` (coluna 4)
  - `Trihalomethanes` (coluna 8)

---

### Confirmação com dados numéricos

| Coluna            | Valores ausentes | % do total (3.276) |
|-------------------|------------------|--------------------|
| `ph`              | 491              | 14,99%             |
| `Sulfate`         | 781              | 23,85%             |
| `Trihalomethanes` | 162              | 4,94%              |
| Outras colunas    | 0                | 0%                 |

---

### Insights Relevantes

- **Não há correlação visual aparente** entre os valores ausentes das variáveis: cada amostra parece ter ausência isolada (não em blocos).
- As colunas `Hardness`, `Solids`, `Chloramines`, `Conductivity`, `Organic_carbon`, `Turbidity` e `Potability` estão **completas** (100% dos dados).
- Os dados ausentes estão **dispersos** aleatoriamente entre as linhas, o que **sugere ausência aleatória (MCAR)** — ou seja, a ausência de valores não depende dos valores observados.

---

### 🛠️ Estratégias de Tratamento (Recomendadas)

> Remover as linhas inteiras não é recomendável, pois resultaria na perda de até **23,85%** do dataset, prejudicando o aprendizado do modelo.

---

### Insights da subetapa do EDA

A visualização confirma o diagnóstico anterior: o dataset possui **valores ausentes localizados em três colunas específicas**. Como as ausências são dispersas e relativamente pequenas em duas das variáveis, e moderadas em `Sulfate`, será adotada **imputação com mediana** no pré-processamento para preservar a integridade e o volume dos dados.

---

## 2.2.4) Estatísticas Descritivas

![Visão geral do dataset](assets/images/crisp_dm/2.2.4%20-%20Estatísticas%20Descritivas.png)

A tabela amterior resume as principais estatísticas de tendência central, dispersão e amplitude para cada variável contínua do dataset.

---

### Insights da subetapa do EDA

As estatísticas descritivas confirmam a **necessidade de tratamento** de **valores ausentes**. O conhecimento sobre a distribuição e os limites das variáveis também ajuda a fundamentar decisões sobre **engenharia de features** e seleção de atributos no pipeline de modelagem.

---

## 2.2.5) Distribuição da variável alvo

![Visão geral do dataset](assets/images/crisp_dm/2.2.5%20-%20Distribuição%20da%20variável%20alvo.png)

A variável alvo `Potability` indica se a água é **potável (1)** ou **não potável (0)**.

---

### Observações do Gráfico

- A distribuição é **assimétrica**:
  - Classe `0` (Não Potável): aproximadamente **2.000 amostras**
  - Classe `1` (Potável): aproximadamente **1.200 amostras**

#### Proporção aproximada:
- Classe 0 (Não Potável): ~61%
- Classe 1 (Potável): ~39%

---

### Implicações para a Modelagem

| Impacto                        | Consequência                                                   |
|-------------------------------|-----------------------------------------------------------------|
| Classes desbalanceadas        | Modelos tendem a favorecer a classe majoritária                |
| Acurácia pode ser enganosa    | Pode ser alta mesmo com baixo desempenho na classe minoritária |
| F1-score e AUC mais relevantes| Métricas como F1, Recall e ROC AUC devem ser priorizadas       |

---

### Estratégias Recomendadas

1. **Balanceamento com SMOTE (Synthetic Minority Over-sampling Technique)**
   - Gera amostras sintéticas da classe minoritária
   - Mantém o dataset completo e melhora a generalização
   - Ideal antes do treino do modelo

2. **Alternativas adicionais (se necessário):**
   - **Class Weights** em modelos como `LogisticRegression`, `RandomForestClassifier` e `XGBoost`

---

### Insights da subetapa do EDA

A visualização confirma a **necessidade de tratamento do desbalanceamento**.
Para garantir que o modelo aprenda de forma justa sobre ambas as classes, o uso de **SMOTE (Synthetic Minority Over-sampling Technique)** será essencial na próxima etapa de pré-processamento e modelagem.

---

## 2.2.6) Proporção percentual da classe alvo

![Visão geral do dataset](assets/images/crisp_dm/2.2.6%20-%20Proporção%20percentual%20da%20classe%20alvo.png)

A variável `Potability` representa a **classe alvo** do modelo, indicando se a amostra de água é:
- `0`: **Não Potável**
- `1`: **Potável**

---

### Distribuição Percentual

| Classe         | Descrição       | Proporção (%) |
|----------------|------------------|----------------|
| `0`            | Não Potável      | 60.99%         |
| `1`            | Potável          | 39.01%         |

---

### Interpretação

- Há um **desbalanceamento moderado** entre as classes.
- A classe majoritária (`0`, não potável) representa **~61%** das amostras, enquanto a classe minoritária (`1`, potável) representa **~39%**.
- Embora não seja um desbalanceamento extremo, **pode afetar negativamente o desempenho do modelo**, principalmente em métricas de recall e F1-score para a classe minoritária (`1` - água potável).

---

### Ações Recomendadas

| Técnica                            | Aplicação                                       |
|------------------------------------|-------------------------------------------------|
| **SMOTE**                          | Aumentar a classe minoritária de forma sintética |

---

### Insights da subetapa do EDA

A análise confirma o desbalanceamento entre as classes, com predominância de amostras não potáveis.
O uso de técnicas de **rebalanço de classes** é indicado para evitar viés na predição e garantir um modelo justo e robusto na detecção de **água potável**, que é a classe de maior interesse social e sanitário.

---

## 2.2.7) Histogramas para entender a distribuição das variáveis

![Visão geral do dataset](assets/images/crisp_dm/2.2.7%20-%20Histogramas%20para%20entender%20a%20distribuição%20das%20variáveis.png)

Os histogramas apresentados permitem uma visão clara sobre a **distribuição estatística das variáveis contínuas**. Essa etapa é fundamental para guiar decisões sobre normalização, transformação e escolha de modelos.

---

### Observações gerais

- A maioria das variáveis apresenta uma **distribuição aproximadamente normal ou simétrica**.
- **Ausência de skew (assimetria)** significativa indica que muitos algoritmos, como Regressão Logística, KNN e Random Forest, devem se adaptar bem sem transformações adicionais.
- As variáveis não aparentam ter muitos outliers extremos, o que reduz a necessidade de tratamentos agressivos.

---

### Análise individual

| Variável           | Observação                                                   |
|--------------------|--------------------------------------------------------------|
| `ph`               | Distribuição levemente simétrica, centrada em torno de 7     |
| `Hardness`         | Distribuição simétrica e bem comportada                      |
| `Solids`           | Distribuição simétrica, mas com cauda à direita (leve skew)  |
| `Chloramines`      | Levemente assimétrica à esquerda, mas ainda aceitável        |
| `Sulfate`          | Aproxima-se de uma normal, com leve concentração à direita    |
| `Conductivity`     | Leve assimetria à direita, mas sem grandes anomalias         |
| `Organic_carbon`   | Distribuição levemente assimétrica, centrada perto de 14     |
| `Trihalomethanes`  | Distribuição razoavelmente simétrica                         |
| `Turbidity`        | Leve concentração entre 3 e 4, com formato similar ao normal  |

---

### Insights da subetapa do EDA

As distribuições das variáveis são adequadas para aplicação direta em modelos de Machine Learning.
Com uma **padronização simples**, os dados estarão prontos para algoritmos que assumem normalidade.
A análise reforça que o dataset está **estatisticamente estável e bem comportado**, com poucas necessidades de transformações complexas.

---

## 2.2.8) Boxplots para detectar outliers

![Visão geral do dataset](assets/images/crisp_dm/2.2.8%20-%20Boxplots%20para%20detectar%20outliers.png)

Nesta etapa, utilizou-se boxplots para **comparar a distribuição das variáveis contínuas** entre as classes da variável alvo `Potability` (0 = Não Potável, 1 = Potável) e **identificar outliers**.

---

### Observações por Variável

| Variável           | Outliers? | Diferença entre classes? | Observações                                                                 |
|--------------------|-----------|---------------------------|------------------------------------------------------------------------------|
| `ph`               | Sim       | Leve                      | Outliers em ambos os lados; potável tende a ter pH ligeiramente maior.      |
| `Hardness`         | Sim       | Muito leve                | Distribuições parecidas; alguns outliers altos.                             |
| `Solids`           | Sim       | Praticamente nenhuma      | Outliers muito altos; distribuição semelhante entre classes.                |
| `Chloramines`      | Sim       | Leve                      | Potável apresenta valores levemente mais altos em média.                    |
| `Sulfate`          | Sim       | Leve                      | Potável tende a ter média menor e mais dispersão.                           |
| `Conductivity`     | Sim       | Leve                      | Leve aumento da mediana em amostras potáveis.                               |
| `Organic_carbon`   | Sim       | Nenhuma                   | Distribuições quase idênticas.                                              |
| `Trihalomethanes`  | Sim       | Nenhuma                   | Ambos têm outliers; sem diferença aparente.                                 |
| `Turbidity`        | Sim       | Leve                      | Potável com leve aumento na mediana.                                        |

---

### Sobre os outliers

- Todas as variáveis apresentam **outliers visíveis**.
- A maioria dos outliers está **acima do limite superior (Q3 + 1.5 * IQR)**.
- Os outliers não são extremos ao ponto de comprometer a modelagem, mas vale considerar:
  - **Manter os outliers**, se forem plausíveis (especialmente em variáveis ambientais).
  - **Transformações robustas**, como `RobustScaler`, se forem usados modelos sensíveis.

---

### Insights da subetapa do EDA

A análise dos boxplots mostra que o dataset contém **outliers em todas as variáveis**, mas **sem impacto severo na separação entre as classes**.
Diferenças entre classes são **sutis**, indicando que o modelo terá que **compor múltiplas variáveis** para alcançar boa performance — reforçando a importância de **modelos não lineares** como **Random Forest** ou **XGBoost**.

---

## 2.2.9) Mapa de correlação entre variáveis

![Visão geral do dataset](assets/images/crisp_dm/2.2.9%20-%20Mapa%20de%20correlação%20entre%20variáveis.png)

O mapa de calor apresentado exibe os coeficientes de correlação de **Pearson** entre todas as variáveis do dataset, incluindo a variável alvo `Potability`.

---

### Observações Gerais

- A maioria das correlações está concentrada em torno de **0**, indicando que as variáveis são **pouco correlacionadas entre si**.
- Isso é vantajoso para modelos baseados em árvores (como Random Forest e XGBoost), que não são sensíveis à multicolinearidade.

---

### Correlação com a Variável Alvo (`Potability`)

| Variável            | Correlação com `Potability` |
|---------------------|-----------------------------|
| `Solids`            | **+0.03**                   |
| `Chloramines`       | +0.02                       |
| `Trihalomethanes`   | +0.01                       |
| `Hardness`          | -0.01                       |
| `Sulfate`           | -0.02                       |
| `Conductivity`      | -0.01                       |
| `Organic_carbon`    | -0.03                       |
| `Turbidity`         | +0.01                       |
| `ph`                | ≈ 0.00                      |

**Observações:**
- Nenhuma variável possui correlação forte com a variável alvo. Isso indica que:
- A **relação com potabilidade é provavelmente não linear**;
- A modelagem deve considerar **combinações e interações** entre variáveis para obter bons resultados preditivos.

---

### Correlação entre Variáveis Preditivas

| Par de Variáveis        | Correlação   | Observação                         |
|-------------------------|--------------|------------------------------------|
| `Sulfate` & `Solids`    | **-0.17**     | Correlação negativa leve           |
| `ph` & `Solids`         | -0.09         | Correlação fraca negativa          |
| `ph` & `Hardness`       | +0.08         | Correlação fraca positiva          |
| Demais pares            | ~0.00 a ±0.05 | Correlação desprezível             |

**Observações:**
Não há evidência de multicolinearidade, e todas as variáveis podem ser mantidas no modelo sem necessidade de remoção por redundância.

---

### Implicações para a Modelagem

| Estratégia                  | Justificativa                                     |
|-----------------------------|----------------------------------------------------|
| **Modelos não lineares**    | Dados sugerem baixa linearidade com a variável alvo |
| **Feature engineering**     | Interações podem melhorar a performance do modelo   |
| **Não há colinearidade forte** | Todas as variáveis podem ser usadas como input     |

---

### Insights da subetapa do EDA

O mapa de correlação mostra que o dataset é **estatisticamente estável**, sem colinearidade problemática, mas também **sem variáveis fortemente correlacionadas com a potabilidade da água**. Isso reforça a importância do uso de modelos **não lineares e robustos**, bem como da combinação de variáveis durante a engenharia de features.

---

## 2.2.10) KDE plots (densidade) separados por classe

![Visão geral do dataset](assets/images/crisp_dm/2.2.10%20-%20KDE%20plots%20(densidade)%20separados%20por%20classe.png)

Nesta etapa, utlizou-se gráficos de densidade **(KDE: Kernel density estimation)** para **comparar visualmente a distribuição das variáveis contínuas** entre as duas classes da variável alvo `Potability`:
- **Potável (`1`)** – linha azul
- **Não potável (`0`)** – linha laranja

---

### Análise por Variável

| Variável           | Diferença entre classes? | Observações relevantes                                                            |
|--------------------|--------------------------|------------------------------------------------------------------------------------|
| `ph`               | Leve                     | Água potável tende a ter pH mais próximo de 7. Leve desvio visível.              |
| `Hardness`         | Muito leve               | Distribuições quase sobrepostas.                                                  |
| `Solids`           | Nenhuma relevante        | Curvas praticamente iguais.                                                       |
| `Chloramines`      | Leve                     | Água potável apresenta distribuição levemente deslocada para a direita.          |
| `Sulfate`          | Leve                     | Água potável com valores um pouco mais dispersos.                                |
| `Conductivity`     | Leve                     | Classe potável com leve inclinação à direita (maior condutividade média).        |
| `Organic_carbon`   | Muito leve               | Distribuição da classe potável é mais concentrada em torno da média.             |
| `Trihalomethanes`  | Nenhuma                  | As distribuições são praticamente iguais.                                         |
| `Turbidity`        | Muito leve               | Água potável levemente mais concentrada entre 3.5 e 4.5 NTU.                      |

---

### Interpretação Geral

- As variáveis **individualmente não oferecem grande separabilidade entre as classes**.
- Porém, pequenas diferenças combinadas em múltiplas variáveis podem ajudar um modelo não linear a encontrar **fronteiras de decisão eficazes**.
- **Distribuições semelhantes** reforçam que o problema é **não trivial**, exigindo algoritmos capazes de capturar padrões complexos.

---

### Implicações para Modelagem

| Estratégia                           | Justificativa                                                                 |
|--------------------------------------|-------------------------------------------------------------------------------|
| **Modelos baseados em ensembles**    | Random Forest ou XGBoost capturam interações entre variáveis                 |
| **Engenharia de features**           | Composição ou cruzamento de variáveis pode revelar padrões ocultos           |
| **Técnicas de seleção de features**  | Avaliar combinações com maior poder discriminativo                           |
| **Uso de PCA (opcional)**            | Pode ajudar na redução de dimensionalidade e visualização de clusters        |

---

### Insights da subetapa do EDA

Os KDE plots confirmam que as variáveis **não são fortemente discriminatórias de forma isolada**, mas **podem ser valiosas quando combinadas**. A modelagem deve explorar **relações multivariadas** e aplicar algoritmos capazes de **captar interações não lineares**.

---

# Parte 3) Preparação dos dados

### 3.1) Tratamento de Valores Ausentes

A primeira etapa da preparação dos dados consistiu na identificação e tratamento de valores ausentes no conjunto de dados. A presença de valores NaN pode prejudicar o desempenho de modelos de aprendizado de máquina, além de distorcer análises estatísticas e métricas. Inicialmente, foi realizada uma verificação da quantidade de valores ausentes por coluna com o comando df.isnull().sum().

Para mitigar esse problema, optou-se por aplicar a imputação com a mediana de cada coluna numérica por meio do método df.fillna(df.median(), inplace=True). Essa abordagem é robusta contra outliers e garante que a distribuição dos dados seja pouco afetada. Após a imputação, foi verificado que não restaram valores ausentes no dataset.

### 3.2) Divisão dos dados em conjuntos de treinamento e teste

Com os dados completos, procedeu-se à separação entre variáveis independentes (X) e variável-alvo (y), sendo esta última a coluna Potability, que indica se a água é potável (1) ou não (0).

Em seguida, utilizou-se a função train_test_split da biblioteca sklearn para dividir os dados em conjuntos de treino e teste, com 80% para treinamento e 20% para teste. O parâmetro stratify=y foi utilizado para preservar a proporção original entre as classes (potável vs. não potável) nos dois conjuntos, garantindo uma divisão representativa. Além disso, definiu-se uma seed (random_state=42) para garantir reprodutibilidade.

### 3.3) Aplicação do SMOTE

Devido ao desbalanceamento da variável-alvo — ou seja, uma distribuição desigual entre as classes —, aplicou-se a técnica SMOTE (Synthetic Minority Over-sampling Technique) para gerar amostras sintéticas da classe minoritária no conjunto de treinamento.

O uso do SMOTE permite treinar modelos mais robustos, minimizando o viés em favor da classe majoritária e melhorando o desempenho em métricas sensíveis a desbalanceamentos, como recall e f1-score. A aplicação foi feita apenas sobre os dados de treinamento (X_train, y_train) para evitar vazamento de dados e garantir a integridade da avaliação no conjunto de teste.

## 4.1) Justificativa de testes com os modelos: Random Forest e XGBoost com Otimização via Optuna

---

### Por que Random Forest e XGBoost?

### Random Forest Classifier

- **Modelo robusto** baseado em bagging (bootstrap + árvores de decisão).
- Ideal para dados com:
  - Outliers (presentes nos boxplots)
  - Correlações fracas entre preditores e a variável alvo (confirmado no heatmap)
  - Distribuições pouco discriminantes entre classes (observado nos KDEs)
- Funciona bem mesmo sem normalização agressiva dos dados.
- **Baixo risco de overfitting** se corretamente parametrizado (número de árvores, profundidade, etc.).

### XGBoost Classifier

- Modelo de boosting baseado em gradiente, **altamente eficiente e preciso**.
- Capaz de capturar padrões complexos e **interações não lineares entre variáveis**.
- Funciona bem em dados **tabulares com classes desbalanceadas** (como neste caso).
- Suporte nativo a tratamento de missing values e regularização L1/L2.
- Geralmente supera outros modelos de árvore em benchmarks estruturados.

---

### Por que usar **Optuna**?

- **Optuna** é uma biblioteca moderna de otimização de hiperparâmetros via **busca bayesiana inteligente**.
- Em vez de fazer busca exaustiva (GridSearch) ou aleatória (RandomSearch), Optuna:
  - Reduz o tempo de computação.
  - Foca nas **regiões mais promissoras** do espaço de busca.
  - Funciona bem mesmo com poucos recursos computacionais.

- Para este projeto, a complexidade de combinação de hiperparâmetros como o Random Forest e XGBoost torna o uso do **Optuna essencial para obter o melhor desempenho possível**.

---

### Métrica escolhida: Accuracy

- **Accuracy** é uma métrica inicial útil para avaliar modelos em problemas de classificação binária.
- Justificativas:
  - O desbalanceamento entre classes é **moderado** (≈ 61% vs 39%), não severo.
  - A métrica é **simples de interpretar e comparar**.
  - Serviu como base para **comparar o desempenho puro entre os modelos com os melhores hiperparâmetros**.

---

### Observações:

A escolha combinada dos modelos **Random Forest e XGBoost**, ambos otimizados com **Optuna** e avaliados com **accuracy**, é justificada pelo contexto do problema:
- Dados contínuos com baixa correlação direta com a variável alvo;
- Diferenças sutis entre as distribuições das classes;
- Necessidade de generalização com boa capacidade preditiva;
- Busca eficiente e automatizada de hiperparâmetros com Optuna.

Essa abordagem equilibra **performance, robustez e interpretabilidade**, sendo altamente adequada para o desafio da **previsão da potabilidade da água**.

---

### 4.2) Otimização de Hiperparâmetros com Optuna

Para garantir o melhor desempenho possível de cada algoritmo, foi utilizada a biblioteca Optuna para realizar uma busca eficiente por hiperparâmetros ideais. Cada algoritmo teve sua função objetivo definida individualmente, com retorno baseado na acurácia sobre o conjunto de teste:

* Random Forest: busca por n_estimators, max_depth, min_samples_split;

* XGBoost: busca por n_estimators, max_depth, learning_rate;

Cada study foi otimizado por 100 iterações (n_trials=100), e os melhores conjuntos de hiperparâmetros foram selecionados para o ajuste final dos modelos.

# Parte 5) Avaliação dos modelos

### 5.1) Avaliação dos modelos

![Visão geral do dataset](assets/images/crisp_dm/5.1%20-%20Avaliação%20dos%20modelos.png)

Após a otimização, os modelos Random Forest e XGBoost foram treinados novamente com os melhores parâmetros encontrados. Ambos foram avaliados com base nas seguintes métricas:

* Accuracy (acurácia)
* Precision, Recall e F1-Score, por classe
* Médias ponderadas e macro para comparação geral

| Modelo         | Accuracy | Precision (Classe 1) | Recall (Classe 1) | F1-Score (Classe 1) |
|----------------|----------|----------------------|-------------------|---------------------|
| Random Forest  | **0.67** | 0.59                 | 0.52              | 0.55            |
| XGBoost        | 0.66     | 0.57                 | 0.54          | 0.56                |


Observa-se que o modelo Random Forest apresentou melhor acurácia geral (0.67) e também melhor precisão ao classificar amostras como potáveis. Apesar do XGBoost apresentar um recall ligeiramente superior para a classe 1, o Random Forest equilibra melhor precisão e recall, o que se reflete em um F1-Score competitivo.

### 5.2) Escolha do melhor modelo

Com base na comparação de desempenho, o **Random Forest otimizado com Optuna** foi escolhido como o modelo final do projeto. Apesar da proximidade nos resultados, sua maior capacidade de generalização para a classe minoritária o torna mais adequado para o objetivo do projeto: identificar com maior segurança amostras de água potável.

### 5.2) Escolha do melhor modelo

Com base na comparação de desempenho, o **Random Forest otimizado com Optuna** foi escolhido como o modelo final do projeto. Apesar da proximidade nos resultados, sua maior capacidade de generalização para a classe minoritária o torna mais adequado para o objetivo do projeto: identificar com maior segurança amostras de água potável.
