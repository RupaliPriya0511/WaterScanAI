# model_registry.py
import mlflow
from mlflow.tracking.client import MlflowClient


class Singleton(type):
    """
    Metaclasse para implementar o padrão Singleton.

    Garante que apenas uma instância da classe seja criada e compartilhada
    ao longo do ciclo de vida da aplicação.
    """

    _instances = {}

    def __call__(cls, *args, **kwargs):
        """
        Verifica se uma instância já existe.
        Se não, cria uma nova e armazena no dicionário _instances.

        Returns:
            Instância única da classe.
        """
        if cls not in cls._instances:
            cls._instances[cls] = super(Singleton, cls).__call__(*args, **kwargs)
        return cls._instances[cls]


class ModelRegistryManager(metaclass=Singleton):
    """
    Classe responsável por registrar e gerenciar versões de modelos no MLflow Registry.

    Utiliza a metaclasse Singleton para garantir que apenas uma instância
    da conexão com o MLflowClient seja usada durante a execução do pipeline.
    """

    def __init__(self):
        """
        Inicializa o cliente de comunicação com o MLflow Tracking Server.
        """
        self.client = MlflowClient()

    def register_and_transition(
        self,
        model_uri: str,
        model_name: str,
        description: str,
        transition_stage='Production',
    ):
        """
        Registra o modelo treinado no MLflow Registry e realiza a transição de estágio.

        Args:
            model_uri (str): URI do modelo salvo (ex: "runs:/<run_id>/model_name").
            model_name (str): Nome único do modelo no registro.
            description (str): Descrição do modelo (utilizada na versão e no nome).
            transition_stage (str, opcional): Estágio de transição. Padrão: "Production".

        Returns:
            model_details: Objeto com informações da versão registrada.
        """
        model_details = mlflow.register_model(model_uri=model_uri, name=model_name)
        self.client.update_registered_model(name=model_name, description=description)
        self.client.update_model_version(
            name=model_name,
            version=model_details.version,
            description='Versão otimizada via Optuna com SMOTE',
        )
        self.client.transition_model_version_stage(
            name=model_name,
            version=model_details.version,
            stage=transition_stage,
            archive_existing_versions=True,
        )
        print(
            f"✅ Modelo '{model_name}' (versão {model_details.version}) promovido para '{transition_stage}'."
        )
        return model_details
