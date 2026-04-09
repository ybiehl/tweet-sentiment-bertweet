"""Utility helpers for saving experiment metadata."""


def class_to_str(obj):
    # Return the name of the class as a string
    if isinstance(obj, type):
        return f"{obj.__module__}.{obj.__name__}"

    raise TypeError(f"Object of type {type(obj)} is not JSON serializable")
