# Credit Risk Scoring

Estime la probabilité qu'un client d'une banque ne rembourse pas sa carte de crédit le mois suivant. Le projet couvre toute la chaîne : analyse des données, entraînement, API sécurisée, interface web et déploiement.

![CI](https://github.com/Elhadj220/credit-risk-scoring/actions/workflows/ci.yml/badge.svg)

**[Application en ligne](https://credit-risk-frontend-i78l.onrender.com)** · **[Documentation de l'API](https://credit-risk-scoring-d8h6.onrender.com/api/docs/)**
Cliquez sur **Essayer la démo** : aucun compte n'est nécessaire.
(hébergement gratuit : la première requête peut prendre une minute)

![Interface d'analyse d'un client](docs/dashboard.png)

## Résultats

Mesurés sur 6 000 clients jamais vus à l'entraînement (30 000 au total, 22 % de défauts) :

| | Seuil 0,50 | Seuil retenu 0,31 |
|---|---|---|
| Défauts détectés (rappel) | 55 % | **84 %** |
| Alertes justifiées (précision) | 51 % | 33 % |
| Défauts manqués | 595 | 218 |
| Fausses alertes | 692 | 2 286 |

ROC-AUC : **0,775** (0,50 pour un modèle sans information).

Le seuil maximise le score F2, qui suppose qu'un défaut manqué coûte plus cher qu'une fausse alerte. Il est choisi par validation croisée sur les données d'entraînement ; le jeu de test ne sert qu'à la mesure finale. À ce niveau, plus d'un client sur deux est signalé : le modèle sert à **orienter un examen humain**, pas à refuser un crédit. Une banque réglerait le seuil sur ses coûts réels.

Ces chiffres sont écrits par l'entraînement dans [`artifacts/metrics.json`](artifacts/metrics.json), et un test vérifie qu'ils correspondent au modèle livré.

## Fonctionnement

```
clean.csv ──> src/models/train.py ──> artifacts/model.joblib + metrics.json
                                                  │
React (frontend/) ── JWT ──> Django REST (predictor/) ──> score, décision
```

- **Modèle** : standardisation et Random Forest réunis dans un seul pipeline scikit-learn, classes pondérées pour compenser le déséquilibre.
- **Variables** : profil, six mois d'historique de remboursement, soldes et paiements agrégés.
- **API** : validation stricte des entrées, JWT, limitation de débit, documentation OpenAPI, sonde de santé.
- **Interface** : formulaire complet, renouvellement automatique de session, messages d'erreur explicites.

## Installation

Prérequis : Python 3.13 et Node.js 22.

```bash
git clone https://github.com/Elhadj220/credit-risk-scoring.git
cd credit-risk-scoring

# API : http://127.0.0.1:8000/api/docs/
python -m venv .venv
source .venv/bin/activate          # Windows : .venv\Scripts\activate
pip install -r requirements-prod.txt
python manage.py migrate
python manage.py createsuperuser
python manage.py runserver

# Interface : http://localhost:5173
cd frontend
npm ci
npm run dev
```

Avec Docker : `DJANGO_SUPERUSER_PASSWORD=<mot de passe> docker compose up`.

`requirements.txt` ajoute les outils des notebooks.

## Tests et entraînement

```bash
python manage.py test tests       # API, données, modèle
cd frontend && npm test           # formulaire
python -m src.models.train        # réentraîne et met à jour artifacts/
```

## Configuration

| Variable | Rôle | Défaut |
|---|---|---|
| `SECRET_KEY` | Clé Django, obligatoire si `DEBUG=False` | clé de développement |
| `DEBUG` | Mode debug | `True` en local, `False` sur Render |
| `ALLOWED_HOSTS` | Domaines autorisés | `localhost,127.0.0.1` |
| `CORS_ALLOWED_ORIGINS` | Origines du frontend | local et démo |
| `DATABASE_URL` | PostgreSQL | SQLite local |
| `DJANGO_SUPERUSER_USERNAME`, `DJANGO_SUPERUSER_PASSWORD` | Compte créé au déploiement | aucun |
| `DEMO_ENABLED` | Accès de démonstration sans mot de passe ni droit d'administration | `false` |
| `VITE_DEMO_ENABLED` | Bouton « Essayer la démo » dans l'interface | `true` en production |
| `VITE_API_URL` | Adresse de l'API vue par l'interface | `http://127.0.0.1:8000/api` |

## Structure

```
src/          Chargement, préparation des variables, entraînement
predictor/    API : validation, calcul du score, vues
api/          Configuration Django
frontend/     Interface React
artifacts/    Modèle et métriques publiés
notebooks/    Analyse exploratoire et modélisation
tests/        Tests Python
```

## Limites

- Les données décrivent des clients taïwanais de 2005 : le modèle n'est pas transposable tel quel à un autre marché.
- Le sexe, l'âge et la situation familiale font partie des variables. C'est acceptable pour une étude, mais un usage réel demanderait une analyse d'équité et, dans beaucoup de pays, leur retrait.

## Données

[Default of Credit Card Clients](https://archive.ics.uci.edu/dataset/350/default+of+credit+card+clients), UCI Machine Learning Repository. Pour refaire la préparation depuis l'origine, placer le fichier `.xls` dans `data/raw/`.

## Auteur

Aladji Yero Gano · [GitHub](https://github.com/Elhadj220) · Licence [MIT](LICENSE)
