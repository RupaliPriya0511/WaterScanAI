# data_pipeline.py
import pandas as pd
from imblearn.over_sampling import SMOTE
from sklearn.model_selection import train_test_split


class DataPipeline:
    """
    Classe responsável por carregar e limpar os dados brutos.

    Métodos:
        - load_and_clean_data: Lê um arquivo CSV, trata valores ausentes e retorna um DataFrame limpo.
    """

    def __init__(self, file_path: str):
        """
        Inicializa a classe com o caminho do arquivo CSV.

        Args:
            file_path (str): Caminho completo para o dataset CSV.
        """
        self.file_path = file_path

    def load_and_clean_data(self) -> pd.DataFrame:
        """
        Carrega os dados do arquivo CSV, imprime os valores ausentes antes e depois da limpeza,
        substitui os valores ausentes pela mediana de cada coluna e retorna o DataFrame limpo.

        Returns:
            pd.DataFrame: DataFrame tratado e pronto para o pré-processamento.
        """
        df = pd.read_csv(self.file_path)
        print('Valores ausentes antes do tratamento:\n', df.isnull().sum())
        df.fillna(df.median(), inplace=True)
        print('Valores ausentes após o tratamento:\n', df.isnull().sum())
        return df


class DataPreprocessor:
    """
    Classe responsável pelo pré-processamento dos dados para machine learning.

    Funções principais:
        - split_data: Separa o dataset em conjuntos de treino e teste.
        - apply_smote: Aplica a técnica de oversampling SMOTE no conjunto de treino.
    """

    def __init__(self, df: pd.DataFrame, target: str):
        """
        Inicializa a classe com o DataFrame e o nome da coluna-alvo (target).

        Args:
            df (pd.DataFrame): Conjunto de dados já limpo.
            target (str): Nome da coluna que representa a variável alvo (ex: 'Potability').
        """
        self.df = df
        self.target = target

    def split_data(self, test_size=0.2, random_state=42):
        """
        Separa os dados em conjuntos de treino e teste, mantendo a proporção da variável alvo.

        Args:
            test_size (float): Proporção do conjunto de teste.
            random_state (int): Semente para reprodutibilidade.

        Returns:
            Tuple: X_train, X_test, y_train, y_test
        """
        X = self.df.drop(columns=[self.target])
        y = self.df[self.target]
        return train_test_split(
            X, y, test_size=test_size, stratify=y, random_state=random_state
        )

    def apply_smote(self, X_train, y_train):
        """
        Aplica a técnica de oversampling SMOTE para balancear as classes do conjunto de treino.

        Args:
            X_train (DataFrame): Atributos do conjunto de treino.
            y_train (Series): Variável alvo do conjunto de treino.

        Returns:
            Tuple: X_train_balanced, y_train_balanced
        """
        over_sampler = SMOTE(random_state=42)
        return over_sampler.fit_resample(X_train, y_train)
