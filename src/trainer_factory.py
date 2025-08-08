# trainer_factory.py
from model_trainer import RandomForestTrainer


class TrainerFactory:
    """
    Fábrica de treinadores que instancia o modelo adequado
    com base no tipo solicitado.

    Atualmente suporta apenas Random Forest, mas pode ser expandido
    para incluir outros tipos como XGBoost, LightGBM, etc.
    """

    @staticmethod
    def create_trainer(model_type: str, X_train, X_test, y_train, y_test):
        """
        Cria e retorna uma instância do treinador correspondente ao tipo de modelo informado.

        Args:
            model_type (str): Nome do modelo desejado (ex: "random_forest").
            X_train (DataFrame): Atributos de treino.
            X_test (DataFrame): Atributos de teste.
            y_train (Series): Alvo de treino.
            y_test (Series): Alvo de teste.

        Returns:
            Um objeto treinador com interface de treino e salvamento.

        Raises:
            ValueError: Se o tipo de modelo não for suportado.
        """
        if model_type.lower() == 'random_forest':
            return RandomForestTrainer(X_train, X_test, y_train, y_test)
        # Aqui podem ser adicionados outros treinadores (por exemplo, XGBoostTrainer, LGBMTrainer, etc.)
        raise ValueError(f"Modelo do tipo '{model_type}' não suportado.")
