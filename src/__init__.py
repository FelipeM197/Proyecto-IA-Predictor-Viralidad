from importlib import import_module

__all__ = ["ingesta", "caracteristicas"]


def __getattr__(nombre: str):
    if nombre in __all__:
        return import_module(f"src.{nombre}")
    raise AttributeError(f"El modulo 'src' no tiene el atributo '{nombre}'.")
