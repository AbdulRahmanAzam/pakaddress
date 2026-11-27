#!/usr/bin/env bash
# Download the public raw sources into data/raw (about 160 MB). Run from the repository root.
set -euo pipefail
mkdir -p data/raw && cd data/raw
curl -sL -o sabbi5.csv "https://huggingface.co/datasets/sabbi5/urdu_Roman_Urdu_Addresses_Dataset/resolve/main/pakistan_addresses_1million.csv"
curl -sL -o PK.zip https://download.geonames.org/export/dump/PK.zip && unzip -o -q PK.zip
for f in areas cities abbreviations provinces; do
  curl -sL -o "pkparser_$f.json" "https://raw.githubusercontent.com/Aqsa-Hamza-Projects/pk-address-parser/HEAD/src/data/$f.json"
done
for p in "List_of_tehsils_of_Punjab,_Pakistan" "List_of_tehsils_of_Sindh" "List_of_tehsils_of_Khyber_Pakhtunkhwa" \
         "List_of_tehsils_of_Balochistan" "List_of_tehsils_of_Azad_Kashmir" "List_of_tehsils_of_Gilgit-Baltistan"; do
  curl -s -A "pakaddress-research/1.0" -o "wiki_$p.json" \
    "https://en.wikipedia.org/w/api.php?action=parse&page=$p&prop=wikitext&format=json&formatversion=2&redirects=1"
done
# Gufhtugu orders (real address strings) need a Kaggle account: kaggle datasets download zusmani/gufhtugu-publications-dataset-challenge -p gp --unzip
echo "done"
