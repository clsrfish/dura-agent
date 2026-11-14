"""Independently hosted Web client for the public Service API."""

from .host import create_app, main

__all__ = ["create_app", "main"]
