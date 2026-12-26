"""Crée le superutilisateur au déploiement, à partir de variables d'environnement."""
import os

import django

os.environ.setdefault("DJANGO_SETTINGS_MODULE", "api.settings")
django.setup()

from django.contrib.auth import get_user_model  # noqa: E402


def main():
    username = os.environ.get("DJANGO_SUPERUSER_USERNAME")
    password = os.environ.get("DJANGO_SUPERUSER_PASSWORD")
    if not username or not password:
        print("DJANGO_SUPERUSER_USERNAME / DJANGO_SUPERUSER_PASSWORD absents : aucun compte créé")
        return
    User = get_user_model()
    if User.objects.filter(username=username).exists():
        print("Le superutilisateur existe déjà")
        return
    User.objects.create_superuser(username, os.environ.get("DJANGO_SUPERUSER_EMAIL", ""), password)
    print("Superutilisateur créé")


if __name__ == "__main__":
    main()
