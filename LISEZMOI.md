# Lancer LyProX sur une nouvelle machine

Ce guide explique comment installer et lancer LyProX sur une machine Windows avec PyCharm.

---

## Prérequis

Vous aurez besoin de **Python** et de **uv** installés sur la machine.

### 1. Installer uv

Ouvrez le terminal intégré de PyCharm (**View > Tool Windows > Terminal**) et exécutez :

```
pip install uv
```

---

## Installation

### 2. Ouvrir le projet dans PyCharm

Dans PyCharm, faites **File > Open** et sélectionnez le dossier du projet.

### 3. Créer l'environnement virtuel et installer les dépendances

Dans le terminal PyCharm, exécutez :

```
uv venv
uv sync --all-extras
```

### 4. Configurer l'interpréteur Python dans PyCharm

Allez dans **File > Settings > Project > Python Interpreter**, cliquez sur **Add Interpreter > Add Local Interpreter**, sélectionnez **Existing** et pointez vers le fichier :

```
.venv\Scripts\python.exe
```

### 5. Activer l'environnement virtuel dans le terminal

Dans le terminal PyCharm, exécutez :

```
.venv\Scripts\activate
```

Vous devriez voir `(lyprox)` apparaître au début de la ligne de commande.


---

## Configuration du fichier `.env`

Ce fichier est **obligatoire**. Sans lui, le serveur refusera de démarrer.

### 6. Créer le fichier `.env`

Dans PyCharm, faites un clic droit sur le dossier du projet > **New > File**, nommez-le `.env` et collez le contenu suivant :

```
DJANGO_ENV="debug"

DJANGO_LOG_LEVEL="WARNING"

DJANGO_SECRET_KEY="votre-cle-secrete-ici"

DJANGO_ALLOWED_HOSTS="localhost 127.0.0.1"

DJANGO_BASE_DIR="C:/chemin/vers/lyprox"

GITHUB_TOKEN="votre-token-github"

DJANGO_ADMIN_EMAIL="votre@email.com"
```

> **Important :** `DJANGO_BASE_DIR` doit contenir le chemin exact vers le dossier du projet. Utilisez des **slashes `/`** et non des backslashes `\`.
>
> Exemple : si le projet est dans `C:\Users\drick\Bureau\lyprox`, écrivez :
> ```
> DJANGO_BASE_DIR="C:/Users/drick/Bureau/lyprox"
> ```

### 7. Générer la clé secrète Django

Dans le terminal PyCharm (environnement activé), exécutez :

```
python -c "from django.core.management.utils import get_random_secret_key; print(get_random_secret_key())"
```

Copiez le résultat et collez-le dans `.env` comme valeur de `DJANGO_SECRET_KEY`.

### 8. Obtenir un token GitHub

Un token GitHub personnel est nécessaire pour charger les jeux de données.
Consultez la [documentation GitHub](https://docs.github.com/fr/authentication/keeping-your-account-and-data-secure/managing-your-personal-access-tokens) pour en créer un, puis collez-le dans `.env` comme valeur de `GITHUB_TOKEN`.

---

## Lancer le serveur

### 9. Appliquer les migrations de base de données

Dans le terminal PyCharm, exécutez :

```
python lyprox/manage.py migrate
```

### 10. Démarrer le serveur

```
python lyprox/manage.py runserver
```

Ouvrez votre navigateur à l'adresse : **http://127.0.0.1:8000**

---

## Résolution des problèmes courants

| Erreur | Cause | Solution |
|---|---|---|
| `PermissionError: [WinError 5] Accès refusé` | `DJANGO_BASE_DIR` pointe vers un mauvais chemin | Corrigez la valeur dans `.env` avec votre chemin local |
| `RuntimeError: Failed to load variables from .env file` | Le fichier `.env` est introuvable | Vérifiez qu'il est bien dans le dossier du projet |
| `KeyError: 'DJANGO_ENV'` | Variable absente du `.env` | Vérifiez le contenu du fichier `.env` |
| `lyprox: command not found` | Environnement virtuel non activé | Relancez l'étape 5 |
