#!/bin/bash
# Range les fichiers téléchargés depuis Pédagogie 3 et prépare l'environnement.
set -e
cd "$(dirname "$0")"
DL="$HOME/Downloads"

# NB : on évite « cp -n » et « [ ] && cmd » : sous macOS, cp -n renvoie 1 si la
# destination existe, ce qui arrêtait le script (set -e) sans message.
if [ -f "$DL/BE_CS2.ipynb" ]; then
  cp "$DL/BE_CS2.ipynb" notebooks/
  # Le notebook de travail n'est créé qu'une fois : on ne l'écrase jamais.
  if [ ! -f notebooks/BE_travail.ipynb ]; then cp notebooks/BE_CS2.ipynb notebooks/BE_travail.ipynb; fi
fi
if [ -f "$DL/BE_CS2.html" ]; then cp "$DL/BE_CS2.html" docs/; fi
if [ -f "$DL/BE_CS2_consignes.html" ]; then cp "$DL/BE_CS2_consignes.html" docs/; fi
if [ -f "$DL/dataset_BE2.zip" ] && [ ! -f data/corpus.jsonl ]; then
  unzip -o -j "$DL/dataset_BE2.zip" -x '__MACOSX/*' -d data/
fi

PY=$(command -v python3.14 || command -v python3)
echo "Python utilisé : $($PY --version)"
[ -d .venv ] || $PY -m venv .venv
source .venv/bin/activate
pip install -q --upgrade pip
pip install -q -r requirements.txt
python -m ipykernel install --user --name be-ml --display-name "BE ML (.venv)"

[ -d .git ] || (git init -q && git add . && git commit -qm "Initialisation du projet BE ML")
ls data/
echo "OK — ouvre le dossier dans VS Code : code ."
