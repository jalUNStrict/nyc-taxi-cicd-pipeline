"""Extend pkgutil namespace path so repo azureml.components coexists with azureml-mlflow."""

__path__ = __import__("pkgutil").extend_path(__path__, __name__)
