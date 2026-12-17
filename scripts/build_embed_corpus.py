#!/usr/bin/env python3
"""Régénère le corpus du routeur tier 0 (EMBED_ROUTER_CORPUS) depuis le jeu du routeur LoRA.

Le corpus sert de prototypes à embed_router : il doit comparer du réel à du réel, sinon le
seuil de 0.65 calibré pour lui laisse passer des décisions fausses. D'où deux exclusions :
  - les exemples simulés (RouterData/exemples_simules.jsonl), écrits à la main ;
  - les exemples avec <last_jarvis> : le tier 0 ne juge que des messages isolés, et un
    message elliptique pris hors de son contexte y deviendrait un prototype trompeur.
Les étiquettes viennent de train.jsonl + valid.jsonl, donc déjà relues pour l'entraînement.

Usage : ./venv/bin/python scripts/build_embed_corpus.py [sortie]
        (sortie par défaut : jarvis-core/JarvisData/embed_router_corpus.jsonl)
"""
import json
import os
import re
import sys

RACINE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ROUTER_DATA = os.path.join(RACINE, "RouterData")
SORTIE = os.path.join(RACINE, "jarvis-core", "JarvisData", "embed_router_corpus.jsonl")


def main() -> None:
    sortie = sys.argv[1] if len(sys.argv) > 1 else SORTIE
    with open(os.path.join(ROUTER_DATA, "exemples_simules.jsonl"), encoding="utf-8") as f:
        simules = {json.loads(l)["message"].strip().lower() for l in f if l.strip()}

    out, vus, n_simules = [], set(), 0
    for nom in ("train.jsonl", "valid.jsonl"):
        with open(os.path.join(ROUTER_DATA, nom), encoding="utf-8") as f:
            for ligne in f:
                messages = json.loads(ligne)["messages"]
                tour = messages[1]["content"]
                if "<last_jarvis>" in tour:
                    continue
                trouve = re.search(r"<message>(.*)</message>", tour, re.S)
                if not trouve:
                    continue
                msg = trouve.group(1).strip()
                cle = msg.lower()
                if cle in simules:
                    n_simules += 1
                    continue
                if cle in vus:
                    continue
                vus.add(cle)
                intents = json.loads(messages[2]["content"])["intents"]
                out.append({"message": msg, "routing": {"intents": intents}})

    with open(sortie, "w", encoding="utf-8") as g:
        for o in out:
            g.write(json.dumps(o, ensure_ascii=False) + "\n")
    print(f"{len(out)} messages réels sans contexte → {sortie} ({n_simules} simulés écartés)")


if __name__ == "__main__":
    main()
