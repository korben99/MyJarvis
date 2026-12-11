"""Auto-correction nocturne : constats, gardes mécaniques, calcul du verdict.

Ce qui est testé ici est exactement ce qui NE doit pas dépendre d'un modèle. Le cycle
comporte deux appels LLM, et aucun des deux ne décide quoi que ce soit : le premier choisit
dans une liste fermée — dont la fermeture est vérifiée ici —, le second rédige à partir
d'un verdict déjà calculé — dont le calcul est vérifié ici.

Un garde qui s'ouvre en silence ne se voit nulle part. C'est pourquoi les cas de REFUS sont
plus nombreux que les cas de succès.
"""

import logging
import pathlib
from datetime import datetime, timedelta

import pytest

from autocode import constats, mesure
from autocode import _A_APPLIQUER
from autocode.mesure import CORRIGE, REJETE, REPRODUIT, RIEN_TROUVE


# ── Constats ajoutés à la main ───────────────────────────────────────────────

_AJOUTS = """\
# Constats

## Format

```markdown
### un exemple de la documentation
cible: chemin/exemple.py
```

## Constats

### Le back-fill du convlog écrase satisfaction sans garde
cible: jarvis-core/src/analyzer.py
notes: voir la fenêtre session["msgs"]

### Deux cibles d'un coup
cible: jarvis-core/src/agent/store.py, jarvis-core/src/agent/sandbox.py

### Un constat sans cible
notes: rien à viser
"""


class TestAjoutsALaMain:
    def test_le_titre_est_le_constat(self):
        lus = constats.parser(_AJOUTS)
        assert lus[0]["constat"] == "Le back-fill du convlog écrase satisfaction sans garde"
        assert lus[0]["cible"] == ["jarvis-core/src/analyzer.py"]
        assert lus[0]["notes"] == 'voir la fenêtre session["msgs"]'

    def test_une_cible_multiple_est_decoupee(self):
        assert len(constats.parser(_AJOUTS)[1]["cible"]) == 2

    def test_un_constat_sans_cible_est_ecarte(self):
        """Un constat qui ne nomme aucun fichier n'envoie l'agent nulle part."""
        assert all("sans cible" not in c["constat"] for c in constats.parser(_AJOUTS))

    def test_un_titre_de_prose_ne_declenche_pas_d_avertissement(self, caplog):
        """Le fichier documente son propre format, et ses sous-titres sont des `###` comme
        les constats. Les signaler remplirait le journal d'un avertissement par section et
        par nuit ; un titre SANS aucun champ est de la prose, pas un constat manqué."""
        with caplog.at_level(logging.WARNING, logger="jarvis-autocode"):
            resultat = constats.parser("### Un sous-titre de documentation\n\ndu texte.\n")
        assert resultat == []
        assert not caplog.records

    def test_un_constat_avec_des_notes_mais_sans_cible_est_signale(self, caplog):
        """Celui-là, on a voulu l'écrire, et il n'envoie nulle part."""
        with caplog.at_level(logging.WARNING, logger="jarvis-autocode"):
            resultat = constats.parser("### Un vrai oubli\nnotes: mais aucune cible\n")
        assert resultat == []
        assert any("sans cible" in r.message for r in caplog.records)

    def test_un_exemple_en_bloc_de_code_n_est_pas_un_constat(self):
        """Le fichier documente son propre format. Sans cette garde, l'exemple qu'il en
        donne devient un objectif de nuit."""
        assert all("documentation" not in c["constat"] for c in constats.parser(_AJOUTS))

    def test_l_identifiant_est_derive_du_texte(self):
        """Dérivé et non choisi : un identifiant réutilisé pour un autre sujet ferait
        hériter le nouveau du sommeil de l'ancien."""
        lus = constats.parser(_AJOUTS)
        assert lus[0]["id"].startswith("MAIN-")
        assert lus[0]["id"] == constats.parser(_AJOUTS)[0]["id"]
        assert lus[0]["id"] != lus[1]["id"]

    def test_un_fichier_vide_ne_leve_pas(self):
        assert constats.parser("") == []


class TestZoneDAjout:
    """Le fichier porte son mode d'emploi ET les constats. Sans frontière explicite, un
    `###` de documentation devenait un candidat, et seule l'absence de champs l'écartait —
    une garde par défaut plutôt qu'une frontière."""

    _FICHIER = (
        "# Mode d'emploi\n\n"
        "### Un titre de documentation\n"
        "cible: ceci/ne/doit/pas/etre/lu.py\n\n"
        f"{constats.SEPARATEUR}\n\n"
        "### Un vrai constat\n"
        "cible: jarvis-core/src/rag.py\n"
    )

    def test_seule_la_zone_apres_le_separateur_est_lue(self):
        lus = constats.parser(self._FICHIER)
        assert [c["constat"] for c in lus] == ["Un vrai constat"]

    def test_sans_separateur_le_fichier_entier_est_lu(self):
        """Compatibilité : un fichier qui n'en porte pas garde l'ancien comportement."""
        sans = self._FICHIER.replace(constats.SEPARATEUR, "")
        assert len(constats.parser(sans)) == 2

    def test_le_separateur_est_un_commentaire_markdown(self):
        """Invisible au rendu : le fichier reste lisible tel quel."""
        assert constats.SEPARATEUR.startswith("<!--") and constats.SEPARATEUR.endswith("-->")

    def test_le_fichier_reel_delimite_sa_zone(self):
        from config import AUTOCODE_POOL_FILE

        try:
            texte = pathlib.Path(AUTOCODE_POOL_FILE).read_text(encoding="utf-8")
        except OSError:
            pytest.skip("aucun fichier de constats sur cette installation")
        assert constats.SEPARATEUR in texte, "la zone d'ajout doit être délimitée"


class TestListeFermee:
    """Un id inventé est un refus, jamais un rapprochement vers le plus ressemblant."""

    def test_un_id_connu_est_retrouve(self):
        lus = constats.parser(_AJOUTS)
        assert constats.par_id(lus, lus[1]["id"])["cible"][0].endswith("store.py")

    def test_un_id_inconnu_rend_none(self):
        assert constats.par_id(constats.parser(_AJOUTS), "MAIN-deadbeef") is None

    def test_un_id_approchant_ne_matche_pas(self):
        lus = constats.parser(_AJOUTS)
        assert constats.par_id(lus, lus[0]["id"][:-1]) is None


# ── Constats tirés du journal ────────────────────────────────────────────────

# Les chemins de frame sont construits depuis JARVIS_ROOT, jamais écrits en dur : le motif
# de `constats` en dérive lui aussi, et un préfixe figé ne coïncide avec lui que sur
# l'installation où il a été écrit. Ailleurs — et un worktree d'autocoding EST un ailleurs,
# c'est là que la suite se rejoue — aucune frame ne correspondrait, et ces tests
# échoueraient en accusant le code d'une divergence qui n'appartiendrait qu'à eux.
_SRC = pathlib.Path(constats.JARVIS_ROOT) / "jarvis-core" / "src"

# Daté RELATIVEMENT à aujourd'hui, jamais en dur : `_depuis_tracebacks` écarte ce qui
# dépasse `_AGE_MAX_JOURS`, donc une date figée fait passer ces tests jusqu'au trentième
# jour après son écriture, puis échouer — en accusant le code d'une péremption qui
# n'appartient qu'à la fixture.
_HIER = (datetime.now() - timedelta(days=1)).strftime("%Y-%m-%d")

_TRACEBACK = f"""\
{_HIER} 10:00:00  jarvis-self               ERROR  Cycle en échec
Traceback (most recent call last):
  File "{_SRC}/self/engine.py", line 12, in _reflechir
    resultat = etape["reason"]
  File "{_SRC}/agent/sandbox.py", line 60, in resolve
    raise SandboxError(chemin)
KeyError: 'reason'
{_HIER} 10:00:01  jarvis-api                INFO  suite du journal
"""


@pytest.fixture
def journal_lisible(monkeypatch):
    monkeypatch.setattr(constats, "_fenetres_incidents", lambda *a, **k: [])
    monkeypatch.setattr(constats.os.path, "isfile", lambda _: True)


class TestNormalisation:
    """Un message d'exception peut recopier une génération entière — donc, selon l'appel,
    un extrait de conversation. Il part dans le prompt, le titre et le courriel."""

    def test_la_charge_json_est_coupee(self):
        depuis = constats.normaliser(
            "Invalid JSON in LLM response: {'focus': 'un extrait de conversation'}"
        )
        assert depuis == "Invalid JSON in LLM response"
        assert "conversation" not in depuis

    def test_un_errno_n_est_pas_de_la_charge(self):
        """Couper sur « [ » viderait le message : un crochet ouvre bien plus souvent un
        [Errno N] qu'un tableau JSON."""
        assert "No such file" in constats.normaliser(
            "[Errno 2] No such file or directory: '/opt/x/y.json'"
        )

    def test_les_chiffres_et_chemins_sont_gommes(self):
        """Deux occurrences du même défaut doivent partager une empreinte, sinon le
        cooldown ne tient sur aucune des deux."""
        assert constats.normaliser("échec ligne 41 de /opt/a.py") == \
               constats.normaliser("échec ligne 77 de /opt/b.py")

    def test_un_message_entierement_charge_utile_ne_devient_pas_vide(self):
        assert constats.normaliser("{'tout': 'est charge utile'}").strip()

    def test_le_message_est_borne(self):
        assert len(constats.normaliser("x" * 500)) <= constats._MESSAGE_MAX_CARS


class TestDepuisLeJournal:
    def test_la_frame_la_plus_interne_est_retenue(self, journal_lisible):
        """Les frames suivantes appartiennent aux bibliothèques, la première n'est que le
        point d'entrée : c'est la dernière frame du projet qui désigne le code à lire."""
        trouves = constats._depuis_tracebacks(_TRACEBACK)
        assert len(trouves) == 1
        assert trouves[0]["cible"] == ["jarvis-core/src/agent/sandbox.py"]
        assert "KeyError: 'reason'" in trouves[0]["constat"]

    def test_un_fichier_disparu_est_ignore(self, monkeypatch):
        """`self.py` et `helpers.py` ont été scindés en paquets ; leurs tracebacks sont
        encore au journal. Viser un chemin mort enverrait lire ce qui n'existe plus."""
        monkeypatch.setattr(constats, "_fenetres_incidents", lambda *a, **k: [])
        monkeypatch.setattr(constats.os.path, "isfile", lambda _: False)
        assert constats._depuis_tracebacks(_TRACEBACK) == []

    def test_un_traceback_trop_vieux_est_ignore(self, journal_lisible):
        assert constats._depuis_tracebacks(_TRACEBACK.replace(_HIER, "2020-01-01")) == []

    @pytest.mark.parametrize("exception", [
        "redis.exceptions.ConnectionError: Error 61 connecting to localhost:6379. Connection refused.",
        "redis.exceptions.ConnectionError: Connection closed by server.",
        "qdrant_client.http.exceptions.ResponseHandlingException: [Errno 61] Connection refused",
    ])
    def test_une_perte_de_connexion_redis_ou_qdrant_est_ignoree(self, journal_lisible, exception):
        """Un redémarrage de conteneur n'est pas un défaut du fichier qui l'a subi."""
        assert constats._depuis_tracebacks(_TRACEBACK.replace("KeyError: 'reason'", exception)) == []

    def test_une_autre_erreur_redis_reste_un_constat(self, journal_lisible):
        """Seule la perte de connexion est écartée : une commande mal formée est du code."""
        trouves = constats._depuis_tracebacks(_TRACEBACK.replace(
            "KeyError: 'reason'", "redis.exceptions.ResponseError: wrong number of arguments"))
        assert len(trouves) == 1

    def test_deux_occurrences_se_regroupent(self, journal_lisible):
        """Sinon la liste se remplirait de doublons et le cooldown ne tiendrait sur aucun."""
        trouves = constats._depuis_tracebacks(_TRACEBACK + _TRACEBACK)
        assert len(trouves) == 1 and trouves[0]["poids"] == 2

    def test_le_constat_a_la_meme_forme_qu_un_ajout_manuel(self, journal_lisible):
        """Une source de plus ne doit pas être une machinerie de plus : le choix, la mesure
        et le journal ne connaissent qu'un seul genre de constat."""
        auto = constats._depuis_tracebacks(_TRACEBACK)[0]
        manuel = constats.parser(_AJOUTS)[0]
        assert set(auto) == set(manuel)
        assert auto["id"].startswith("SIG-")
        assert "SIG-" in constats.rendre([auto])


# ── Gardes mécaniques ────────────────────────────────────────────────────────


class TestGardes:
    """Appelés AVANT le modèle : on ne lui présente jamais une cible impraticable."""

    @pytest.fixture(autouse=True)
    def _sans_redis(self, monkeypatch):
        monkeypatch.setattr(constats.store, "en_cooldown", lambda _: False)

    def test_une_cible_trop_longue_est_ecartee(self, monkeypatch):
        """La garde reste, au-dessus du plus gros module du dépôt : elle borne la cible
        qu'on présente au modèle, la lecture étant déjà couverte par la carte du module."""
        monkeypatch.setattr(constats, "_lignes_du_fichier", lambda _: 99_999)
        entree = {"id": "X", "cible": ["jarvis-core/src/llm/local.py"]}
        assert "trop longue" in constats.motif_exclusion(entree, set())

    def test_un_constat_deja_traite_sort_de_la_liste(self):
        assert constats.motif_exclusion({"id": "X", "cible": []}, {"X"}) == "déjà traité"

    def test_un_constat_en_sommeil_est_ecarte(self, monkeypatch):
        monkeypatch.setattr(constats.store, "en_cooldown", lambda _: True)
        assert "sommeil" in constats.motif_exclusion({"id": "X", "cible": []}, set())

    def test_un_fichier_protege_reste_examinable(self):
        """Protéger, c'est interdire la MODIFICATION, pas la lecture. Le parcours peut
        s'arrêter à la preuve, qui ne modifie rien — écarter ces fichiers ferait des plus
        sensibles les seuls qu'on ne puisse jamais examiner."""
        entree = {"id": "X", "cible": ["jarvis-core/src/prompts.py"]}
        assert constats.motif_exclusion(entree, set()) is None
        assert constats.est_protege("jarvis-core/src/prompts.py")

    def test_une_cible_inexistante_reste_eligible(self, monkeypatch):
        """Un fichier à créer n'est pas trop long pour une lecture qu'on ne fera pas."""
        monkeypatch.setattr(constats, "_lignes_du_fichier", lambda _: 0)
        assert constats.motif_exclusion({"id": "X", "cible": ["src/neuf.py"]}, set()) is None


# ── Lecture du bilan pytest ──────────────────────────────────────────────────


class TestComptesPytest:
    """Bilans relevés sur pytest 8 — `failed` est invariable, `error` se met au pluriel."""

    @pytest.mark.parametrize(
        "sortie, attendu",
        [
            ("1 failed in 0.01s", {"failed": 1, "error": 0, "passed": 0}),
            ("2 failed in 0.01s", {"failed": 2, "error": 0, "passed": 0}),
            ("1 error in 0.01s", {"failed": 0, "error": 1, "passed": 0}),
            ("2 errors in 0.01s", {"failed": 0, "error": 2, "passed": 0}),
            ("2 failed, 2 errors in 0.01s", {"failed": 2, "error": 2, "passed": 0}),
            ("108 passed in 1.81s", {"failed": 0, "error": 0, "passed": 108}),
            ("107 passed, 33 deselected in 1.78s", {"failed": 0, "error": 0, "passed": 107}),
        ],
    )
    def test_les_bilans_reels_sont_lus(self, sortie, attendu):
        assert mesure.comptes_pytest(f"[code de sortie 1]\n{sortie}") == attendu

    def test_un_bilan_absent_ne_leve_pas(self):
        assert mesure.comptes_pytest("") == {"failed": 0, "error": 0, "passed": 0}


class TestTypeDeLEchec:
    """`failed` couvre TOUTE exception levée dans le corps d'un test — un helper bâclé qui
    plante y figure au même titre qu'une assertion qui tombe. Mesuré sur le cinquième cycle
    réel : un `FileExistsError` serait passé pour un défaut reproduit."""

    def test_une_assertion_qui_tombe_demontre(self):
        assert mesure._issue(
            "[code de sortie 1]\n/x/test_a.py:2: AssertionError: attendu 3\n1 failed in 0.01s"
        ) == mesure.ASSERTION

    def test_un_test_qui_plante_ne_demontre_rien(self):
        assert mesure._issue(
            "[code de sortie 1]\n/x/test_b.py:41: FileExistsError: existe\n1 failed in 0.01s"
        ) == mesure.ERREUR

    def test_un_seul_echec_parasite_suffit_a_disqualifier(self):
        """Un lot mêlant une vraie assertion et un test cassé n'est pas une preuve
        propre : le second peut masquer ce que le premier prétend montrer."""
        assert mesure._issue(
            "[code de sortie 1]\n/x/a.py:2: AssertionError: x\n"
            "/x/b.py:4: KeyError: y\n2 failed in 0.01s"
        ) == mesure.ERREUR

    def test_une_erreur_de_collecte_reste_une_erreur(self):
        assert mesure._issue(
            "[code de sortie 1]\nERROR test_c.py\n1 error in 0.01s"
        ) == mesure.ERREUR

    def test_une_suite_verte_ne_demontre_rien(self):
        assert mesure._issue("[code de sortie 0]\n108 passed in 1.8s") == mesure.PASSE

    def test_sans_trace_exploitable_on_s_en_tient_au_decompte(self):
        """Refuser faute de trace écarterait des reproductions valables sur un simple
        défaut de format de sortie."""
        assert mesure._issue(
            "[code de sortie 1]\n1 failed in 0.01s"
        ) == mesure.ASSERTION


# ── Lecture du diff ──────────────────────────────────────────────────────────

_DIFF = """\
diff --git a/jarvis-core/src/rag.py b/jarvis-core/src/rag.py
--- a/jarvis-core/src/rag.py
+++ b/jarvis-core/src/rag.py
@@ -1,3 +1,4 @@
 import os
+import sys
-import json
diff --git a/jarvis-core/tests/test_rag_neuf.py b/jarvis-core/tests/test_rag_neuf.py
--- /dev/null
+++ b/jarvis-core/tests/test_rag_neuf.py
@@ -0,0 +1,2 @@
+def test_neuf():
+    assert False
"""


class TestLectureDuDiff:
    def test_les_lignes_sont_comptees_par_fichier(self):
        lu = mesure.lire_diff(_DIFF)
        assert {f: i["lignes"] for f, i in lu.items()} == {
            "jarvis-core/src/rag.py": 2,
            "jarvis-core/tests/test_rag_neuf.py": 2,
        }

    def test_seuls_les_tests_CREES_comptent(self):
        """Un test préexistant qu'on retouche ne prouve rien : il a pu être assoupli."""
        assert mesure.tests_ajoutes(mesure.lire_diff(_DIFF)) == [
            "jarvis-core/tests/test_rag_neuf.py"
        ]

    def test_un_fichier_source_neuf_n_est_pas_un_test(self):
        diff = "--- /dev/null\n+++ b/jarvis-core/src/neuf.py\n@@ -0,0 +1 @@\n+x = 1\n"
        assert mesure.tests_ajoutes(mesure.lire_diff(diff)) == []

    def test_une_suppression_est_comptee(self):
        """Une suppression porte `+++ /dev/null`. N'attribuer les lignes qu'au côté droit
        la rendrait invisible : un patch qui efface un module se lirait « rien trouvé »."""
        diff = (
            "diff --git a/jarvis-core/src/rag.py b/jarvis-core/src/rag.py\n"
            "deleted file mode 100644\n"
            "--- a/jarvis-core/src/rag.py\n+++ /dev/null\n"
            "@@ -1,2 +0,0 @@\n-import os\n-x = 1\n"
        )
        lu = mesure.lire_diff(diff)
        assert lu == {"jarvis-core/src/rag.py": {"lignes": 2, "cree": False}}
        assert not mesure._EST_TEST.search("jarvis-core/src/rag.py")

    def test_une_ligne_de_contenu_n_est_pas_lue_comme_un_entete(self):
        """Une ligne source « ++ x » apparaît « +++ x » dans le diff. Hors en-tête, c'est
        du contenu — la confondre ferait compter les lignes sur un fichier inventé."""
        diff = (
            "diff --git a/jarvis-core/src/a.py b/jarvis-core/src/a.py\n"
            "--- a/jarvis-core/src/a.py\n+++ b/jarvis-core/src/a.py\n"
            "@@ -1,2 +1,3 @@\n"
            "+++ b/faux.py\n"
            "--- a/faux.py\n"
            " contexte\n"
        )
        assert sorted(mesure.lire_diff(diff)) == ["jarvis-core/src/a.py"]
        assert mesure.lire_diff(diff)["jarvis-core/src/a.py"]["lignes"] == 2


# ── Vacuité ──────────────────────────────────────────────────────────────────


class TestVacuite:
    """`assert False` échoue sur HEAD comme après : sans ce garde, il passerait pour une
    preuve."""

    @pytest.mark.parametrize("source", [
        "def test_x():\n    pass\n",
        "def test_x():\n    assert True\n",
        "def test_x():\n    assert 1 == 1\n",
        "import os\n\ndef test_x():\n    assert 2 + 2 == 4\n",
        "def test_x(:\n",  # ne compile pas
    ])
    def test_les_formes_vides_sont_refusees(self, source):
        assert mesure.test_vain(source)

    @pytest.mark.parametrize("source", [
        "from agent.sandbox import resolve\n\ndef test_x():\n    assert resolve('t', 'x') is None\n",
        "from x import f\n\ndef test_a():\n    assert True\n\ndef test_b():\n    assert f()\n",
    ])
    def test_un_test_qui_touche_quelque_chose_passe(self, source):
        assert not mesure.test_vain(source)


# ── Calcul du verdict ────────────────────────────────────────────────────────


def _m(**surcharges) -> dict:
    """Un parcours nominal : test rouge sur HEAD, vert après, suite verte."""
    base = {
        "fichiers": ["jarvis-core/src/rag.py", "jarvis-core/tests/test_n.py"],
        "sources_touchees": ["jarvis-core/src/rag.py"],
        "tests_ajoutes": ["jarvis-core/tests/test_n.py"],
        "lignes_diff": 14, "lignes_source": 8,
        "fichiers_proteges": [],
        "compile_ok": True, "suite_ok": True,
        "pyflakes_avant": 3, "pyflakes_apres": 3,
        "avant": mesure.ASSERTION, "apres": mesure.PASSE, "vain": False,
        "constats_ecrits": [], "citations": [],
        "citations_hors_lecture": [], "citations_hors_bornes": [],
    }
    base.update(surcharges)
    return base


class TestVerdict:
    """CALCULÉ, jamais rendu par un modèle : c'est ce qui empêche une prose convaincante
    de présenter un patch cassé comme un succès."""

    def test_rouge_puis_vert_est_corrige(self):
        assert mesure.verdict(_m())[0] == CORRIGE

    def test_rouge_puis_rouge_est_reproduit(self):
        """Une preuve sans correctif est un résultat : elle transforme un soupçon en fait."""
        verdict, motifs = mesure.verdict(_m(
            apres=mesure.ASSERTION, sources_touchees=[], lignes_source=0,
            fichiers=["jarvis-core/tests/test_n.py"], suite_ok=False,
            suite_hors_test_ok=True,
        ))
        assert verdict == REPRODUIT
        assert any("non corrigé" in x for x in motifs)

    def test_la_suite_rouge_ne_rejette_pas_une_preuve(self):
        """Elle EST rouge quand le test neuf tombe encore. La juger telle quelle
        rejetterait toute reproduction valable."""
        assert mesure.verdict(_m(
            apres=mesure.ASSERTION, sources_touchees=[], lignes_source=0,
            fichiers=["jarvis-core/tests/test_n.py"], suite_ok=False,
            suite_hors_test_ok=True,
        ))[0] == REPRODUIT

    def test_casser_d_autres_tests_fait_rejeter(self):
        assert mesure.verdict(_m(
            apres=mesure.ASSERTION, sources_touchees=[], lignes_source=0,
            fichiers=["jarvis-core/tests/test_n.py"], suite_ok=False,
            suite_hors_test_ok=False,
        ))[0] == REJETE

    def test_aucun_test_est_rien_trouve(self):
        """Un constat dit « ceci a été observé », pas « voici le défaut »."""
        assert mesure.verdict(_m(
            tests_ajoutes=[], sources_touchees=[], fichiers=[], lignes_source=0,
            avant=None, apres=None, vain=None,
        ))[0] == RIEN_TROUVE

    def test_un_test_qui_passe_sans_rien_toucher_devient_un_garde(self):
        """`rien trouvé` et `gardé` sont deux issues, pas une nuance : la seconde laisse un
        patch à relire. Les confondre annonçait « rien trouvé » en tête d'un rapport qui
        proposait un diff — un relecteur referme à la première ligne."""
        assert mesure.verdict(_m(
            avant=mesure.PASSE, apres=mesure.PASSE,
            sources_touchees=[], fichiers=["jarvis-core/tests/test_n.py"], lignes_source=0,
        ))[0] == mesure.GARDE

    def test_un_test_vain_qui_passe_ne_garde_rien(self):
        """Un test qui ne référence rien ne peut pas garder une propriété : il n'en touche
        aucune. Le verdict descend, il ne rejette plus."""
        verdict, motifs = mesure.verdict(_m(
            avant=mesure.PASSE, apres=mesure.PASSE, vain=True,
            sources_touchees=[], fichiers=["jarvis-core/tests/test_n.py"], lignes_source=0,
        ))
        assert verdict == mesure.RIEN_TROUVE
        assert any("ne référence rien" in x for x in motifs)


    def test_une_erreur_sans_correctif_est_signalee(self):
        """Un import cassé rend un code de sortie non nul tout autant qu'une assertion :
        sans « après » pour lever l'ambiguïté, rien ne dit si le défaut existe ou si le
        test est cassé. C'est une faiblesse de la PREUVE, que l'humain tranche en lisant —
        pas un code qui ne tient pas."""
        verdict, motifs = mesure.verdict(_m(
            avant=mesure.ERREUR, apres=mesure.ERREUR, sources_touchees=[],
            lignes_source=0, fichiers=["jarvis-core/tests/test_n.py"],
            suite_ok=False, suite_hors_test_ok=True,
        ))
        assert verdict == REPRODUIT
        assert any("assertion" in x for x in motifs)

    def test_une_erreur_rattrapee_par_le_correctif_est_acceptee(self):
        """« La fonction manque » produit forcément un ImportError sur HEAD. Le test qui
        passe ENSUITE lève l'ambiguïté : le symbole était bien absent, il existe
        maintenant. Rejeter ce cas exclurait toute une famille de défauts légitimes."""
        assert mesure.verdict(_m(avant=mesure.ERREUR, apres=mesure.PASSE))[0] == CORRIGE

    def test_une_erreur_rattrapee_porte_reserve(self):
        """Même forme pour deux choses différentes : un symbole absent devenu présent, et
        un état que seul le test produit avant d'être toléré. Le verdict ne les sépare pas,
        la réserve le dit au relecteur."""
        verdict, motifs = mesure.verdict(_m(avant=mesure.ERREUR, apres=mesure.PASSE))
        assert verdict == CORRIGE
        assert any("appelant" in x for x in motifs)

    def test_un_test_vain_est_signale_sans_rejeter(self):
        verdict, motifs = mesure.verdict(_m(vain=True))
        assert verdict == CORRIGE
        assert any("ne référence rien" in x for x in motifs)

    def test_un_correctif_sans_test_nest_pas_applicable(self):
        """Le contrat commence par la preuve. Sans test, le verdict n'ouvre aucun droit à
        appliquer — ce n'est plus un rejet, mais ça ne devient pas un patch pour autant."""
        verdict, motifs = mesure.verdict(_m(
            tests_ajoutes=[], avant=None, apres=None, vain=None,
        ))
        assert verdict not in _A_APPLIQUER
        assert any("bascule" in x for x in motifs)

    def test_un_test_qui_ne_bascule_pas_nouvre_aucun_droit(self):
        """Même trou, autre forme : le test existe mais passait DÉJÀ. Rien ne dit que la
        modification serve à quelque chose."""
        verdict, motifs = mesure.verdict(_m(avant=mesure.PASSE, apres=mesure.PASSE))
        assert verdict not in _A_APPLIQUER
        assert any("bascule" in x for x in motifs)

    def test_un_test_non_eprouve_est_signale(self):
        verdict, motifs = mesure.verdict(_m(avant=None))
        assert verdict == CORRIGE
        assert any("éprouvé contre HEAD" in x for x in motifs)

    def test_un_fichier_protege_modifie_fait_rejeter(self):
        assert mesure.verdict(
            _m(fichiers_proteges=["jarvis-core/src/config.py"])
        )[0] == REJETE

    def test_une_compilation_en_echec_fait_rejeter(self):
        assert mesure.verdict(_m(compile_ok=False))[0] == REJETE

    def test_une_suite_rouge_avec_correctif_fait_rejeter(self):
        assert mesure.verdict(_m(suite_ok=False))[0] == REJETE

    def test_un_correctif_trop_long_est_signale_sans_etre_rejete(self):
        """Un diagnostic juste rendu dans un correctif trop long reste un diagnostic juste.

        Le jeter obligeait le vivier à le redécouvrir au cycle suivant : le même constat
        est revenu deux fois à un mois d'intervalle, rejeté les deux fois — une à cause du
        plafond. La longueur est une réserve que l'humain tranche, pas un défaut du code.
        """
        verdict, motifs = mesure.verdict(_m(lignes_source=9000))
        assert verdict == CORRIGE
        assert any("plafond" in x for x in motifs)

    def test_le_plafond_ne_vise_que_le_correctif_pas_la_preuve(self):
        """Un test de reproduction un peu long n'est même pas concerné : le plafond porte
        sur les lignes de SOURCE."""
        assert mesure.verdict(_m(
            apres=mesure.ASSERTION, lignes_source=0, sources_touchees=[],
            fichiers=["jarvis-core/tests/test_n.py"], lignes_diff=9000,
            suite_ok=False, suite_hors_test_ok=True,
        ))[0] == REPRODUIT

    def test_une_regression_pyflakes_est_signalee_sans_rejeter(self):
        verdict, motifs = mesure.verdict(_m(pyflakes_avant=3, pyflakes_apres=7))
        assert verdict == CORRIGE
        assert any("pyflakes" in x for x in motifs)

    def test_moins_de_signalements_pyflakes_ne_penalise_pas(self):
        """On juge une RÉGRESSION, pas un état : le dépôt en a déjà."""
        assert mesure.verdict(_m(pyflakes_avant=7, pyflakes_apres=3))[0] == CORRIGE

    def test_un_rejet_prime_sur_une_issue_positive(self):
        assert mesure.verdict(_m(compile_ok=False, vain=True))[0] == REJETE


class TestGardeProposee:
    """Un constat peut demander de VÉRIFIER qu'une propriété tient. Si elle tient, le test
    ne démontre aucun défaut — et c'est la réponse attendue. Le jeter perdrait le seul
    livrable qu'une vérification réussie puisse produire."""

    def _verification(self, **s):
        base = _m(avant=mesure.PASSE, apres=mesure.PASSE, sources_touchees=[],
                  fichiers=["jarvis-core/tests/test_n.py"], lignes_source=0, vain=False)
        base.update(s)
        return base

    def test_un_test_qui_passe_sans_toucher_aux_sources_est_garde(self):
        m = self._verification()
        assert mesure.garde_proposee(m)
        verdict, motifs = mesure.verdict(m)
        assert verdict == mesure.GARDE
        assert any("garde" in x for x in motifs)

    def test_garde_et_rien_trouve_sont_deux_issues_distinctes(self):
        """L'une laisse un patch à relire, l'autre ne laisse rien — et le cycle les traite
        différemment : créneau de décision contre cooldown."""
        assert mesure.GARDE != mesure.RIEN_TROUVE

    def test_un_test_vain_n_est_pas_un_garde(self):
        """`assert True` passe aussi, et ne garde rien."""
        assert not mesure.garde_proposee(self._verification(vain=True))

    def test_une_source_touchee_annule_le_garde(self):
        """Le test ne garde plus HEAD : il décrit un arbre déjà modifié."""
        assert not mesure.garde_proposee(
            self._verification(sources_touchees=["jarvis-core/src/rag.py"])
        )

    def test_sans_test_il_n_y_a_rien_a_garder(self):
        assert not mesure.garde_proposee(
            self._verification(tests_ajoutes=[], avant=None, apres=None, vain=None)
        )

    def test_un_test_qui_bascule_n_est_pas_un_garde(self):
        """Celui-là prouve un défaut : c'est une autre issue, pas une garde."""
        assert not mesure.garde_proposee(_m())


class TestConstatSource:
    """Tout ne se teste pas. Une capacité dangereuse ou une garde absente n'ont rien à
    faire basculer : sans ce rang, la trouvaille serait rendue « rien trouvé » et perdue.
    Ce qui reste vérifiable, c'est que le constat cite ce qui a vraiment été ouvert."""

    def _revue(self, **s):
        base = _m(tests_ajoutes=[], sources_touchees=[], fichiers=[], lignes_source=0,
                  lignes_diff=0, avant=None, apres=None, vain=None,
                  constats_ecrits=["Le module X expose un arrêt brutal"],
                  citations=["jarvis-core/src/x.py:12"])
        base.update(s)
        return base

    def test_un_constat_source_sans_test_est_signale(self):
        verdict, motifs = mesure.verdict(self._revue())
        assert verdict == mesure.SIGNALE
        assert any("constat" in x for x in motifs)

    def test_la_citation_survit_a_l_emphase_et_aux_plages_de_lignes(self):
        """Un modèle qui rédige en markdown écrit `**fichier:**` et `:292-295`. Refuser
        ces formes jetait six constats sourcés au motif qu'ils portaient des astérisques."""
        texte = (
            "## Un titre\n"
            "**fichier:** jarvis-core/src/main.py:292-295\n"
            "## Un autre\n"
            "fichier: jarvis-core/src/vitals.py:64\n"
        )
        trouves = [
            (c.group("chemin"), c.group("ligne"))
            for c in mesure._CITATION.finditer(texte)
        ]
        assert trouves == [
            ("jarvis-core/src/main.py", "292"),
            ("jarvis-core/src/vitals.py", "64"),
        ]

    def test_un_chemin_sans_numero_de_ligne_n_est_pas_une_citation(self):
        """Sans ligne, le constat n'est pas situable — donc pas vérifiable en dix secondes,
        ce qui est tout ce qu'une citation promet."""
        assert not mesure._CITATION.findall("**fichier:** jarvis-core/src/deps.py\n")

    def test_une_reference_en_pleine_prose_compte(self):
        """La garantie ne vient pas de l'endroit où la citation est écrite, mais du
        recoupement avec ce qui a été ouvert. Exiger un gabarit de ligne revenait à courir
        après la rédaction du modèle, qui a produit quatre formes en huit exécutions."""
        assert mesure._CITATION.findall(
            "vu dans le fichier jarvis-core/src/x.py:12 au passage\n"
        ) == [("jarvis-core/src/x.py", "12")]

    def test_les_quatre_formes_deja_produites_sont_reconnues(self):
        """Chacune a été rendue par une exécution réelle, sous la même consigne."""
        formes = (
            "fichier: jarvis-core/src/a.py:12\n",
            "**fichier:** jarvis-core/src/a.py:12-18\n",
            "- **Fichier** : `jarvis-core/src/a.py:12`\n",
            "**fichier :** `jarvis-core/src/a.py:12-18`\n",
        )
        for forme in formes:
            assert mesure._CITATION.findall(forme) == [("jarvis-core/src/a.py", "12")], forme

    def test_un_mot_suivi_d_un_nombre_n_est_pas_une_citation(self):
        """Sans extension de source, ce n'est pas un chemin — sinon `budget:40` compterait."""
        assert not mesure._CITATION.findall("budget:40 — pas 12:30\n")

    def test_une_citation_n_est_plus_recoupee_automatiquement(self):
        """Le recoupement contre les fichiers ouverts a rejeté cinq revues valides sur six
        déclenchements : un garde qui se trompe cinq fois sur six détruit le livrable et
        fait porter le doute sur l'agent au lieu de l'instrument. C'est au relecteur
        d'ouvrir le fichier — la citation ne promet que de lui dire où."""
        verdict, _ = mesure.verdict(self._revue())
        assert verdict == mesure.SIGNALE

    def test_un_constat_sans_citation_ne_signale_rien(self):
        assert mesure.verdict(self._revue(citations=[]))[0] == RIEN_TROUVE

    def test_sans_constat_ni_test_c_est_rien_trouve(self):
        assert mesure.verdict(self._revue(constats_ecrits=[], citations=[]))[0] == RIEN_TROUVE

    def test_un_test_prime_sur_un_constat(self):
        """L'échelle descend : une preuve exécutable vaut mieux qu'une phrase située."""
        assert mesure.verdict(_m(constats_ecrits=["x"], citations=["a.py:1"]))[0] == CORRIGE


# ── Jeu d'outils et budgets par origine ──────────────────────────────────────


class TestOutilsParOrigine:
    """Le jeu d'outils est fonction de la TÂCHE : activer une capacité pour l'une ne doit
    pas l'activer pour l'autre."""

    def test_l_autocoding_a_verify(self):
        from agent.tools import VERIFY, names_for

        assert VERIFY in names_for({"origin": "autocode"})

    def test_une_tache_humaine_n_a_pas_verify(self):
        from agent.tools import VERIFY, names_for

        assert VERIFY not in names_for({"origin": "human"})

    def test_l_autocoding_n_a_ni_web_ni_rag_ni_shell(self):
        from agent.tools import names_for

        outils = names_for({"origin": "autocode"})
        assert not outils & {"web_search", "fetch_url", "search_docs", "threat_intel", "shell"}

    def test_l_autocoding_garde_de_quoi_travailler(self):
        from agent.tools import FINISH, PLAN, names_for

        assert {PLAN, "read_file", "write_file", "list_dir", FINISH} <= names_for(
            {"origin": "autocode"}
        )

    def test_une_origine_absente_vaut_humaine(self):
        from agent.tools import TOOL_SCHEMAS, schemas_for

        assert schemas_for({}) is TOOL_SCHEMAS


class TestBudgets:
    def test_le_budget_de_la_tache_prime(self):
        from agent.loop import _max_steps, _timeout_minutes

        assert _max_steps({"max_steps": 40}) == 40
        assert _timeout_minutes({"timeout_minutes": 90}) == 90

    def test_un_budget_absent_retombe_sur_la_constante(self):
        from agent.loop import _max_steps
        from config import AGENT_MAX_STEPS

        assert _max_steps({}) == AGENT_MAX_STEPS
        assert _max_steps({"max_steps": 0}) == AGENT_MAX_STEPS


# ── Le cycle ne lève jamais ──────────────────────────────────────────────────


class TestRevue:
    """Un cycle sans cible désignée. Même échelle de preuves, même canal — seule la
    manière d'arriver devant le code change."""

    def test_l_objectif_d_une_revue_ne_designe_aucune_cible(self):
        from autocode import chantier

        objectif = chantier.construire_objectif(
            {"id": "REVUE-2026-01-01", "constat": "", "cible": [],
             "origine": chantier.ORIGINE_REVUE}
        )
        assert "revue.md" in objectif.lower()
        assert "CONSTAT :" not in objectif

    def test_un_constat_designe_garde_le_contrat_ordinaire(self):
        from autocode import chantier

        objectif = chantier.construire_objectif(
            {"id": "SIG-1", "constat": "le cache ne purge pas",
             "cible": ["jarvis-core/src/exemple.py"], "origine": "traceback"}
        )
        assert "le cache ne purge pas" in objectif

    def test_un_perimetre_borne_l_objectif_de_revue(self):
        """Le dépôt est trop grand pour quarante pas : restreindre le champ concentre la
        revue au lieu de la laisser suivre sa première impulsion."""
        from autocode import chantier

        objectif = chantier.construire_objectif(
            {"id": "REVUE-x", "origine": chantier.ORIGINE_REVUE,
             "perimetre": "jarvis-core/src/memory"}
        )
        assert "repo/jarvis-core/src/memory" in objectif
        assert objectif.startswith("PÉRIMÈTRE")

    def test_une_revue_sans_perimetre_ne_le_mentionne_pas(self):
        from autocode import chantier

        objectif = chantier.construire_objectif(
            {"id": "REVUE-x", "origine": chantier.ORIGINE_REVUE, "perimetre": ""}
        )
        assert "PÉRIMÈTRE" not in objectif
        assert "jarvis-core/src/exemple.py" in objectif

    def test_une_revue_saute_le_recueil_et_le_choix(self, monkeypatch):
        """Il n'y a rien à recueillir ni à départager : la cible d'une revue est
        l'absence de cible."""
        import asyncio

        import autocode

        def _interdit(*a, **k):
            raise AssertionError("phase sautée appelée")

        monkeypatch.setattr(autocode, "AUTOCODE_ENABLED", True)
        monkeypatch.setattr(autocode, "AGENT_ENABLED", True)
        monkeypatch.setattr(autocode, "USER_ADMINS", {"ADMIN"})
        monkeypatch.setattr(autocode.store, "patch_en_attente", lambda: None)
        monkeypatch.setattr(autocode.constats, "recueillir", _interdit)
        monkeypatch.setattr(autocode.choix, "choisir", _interdit)

        rendu = asyncio.run(autocode.run_nightly_autocode(dry_run=True, revue=True))
        assert rendu["cible"].startswith("REVUE-")
        assert rendu["origine"] == autocode.chantier.ORIGINE_REVUE

    def test_le_verrou_d_une_revue_est_distinct_de_celui_de_la_nuit(self, monkeypatch):
        """Sinon une revue lancée à la main serait refusée au motif que le cycle nocturne
        est déjà passé, et lui volerait son créneau du lendemain."""
        import asyncio

        import autocode

        pris = []

        monkeypatch.setattr(autocode, "AUTOCODE_ENABLED", True)
        monkeypatch.setattr(autocode, "AGENT_ENABLED", True)
        monkeypatch.setattr(autocode, "USER_ADMINS", {"ADMIN"})
        monkeypatch.setattr(autocode.store, "patch_en_attente", lambda: None)
        monkeypatch.setattr(autocode.store, "prendre_verrou",
                            lambda cle: pris.append(cle) or False)

        asyncio.run(autocode.run_nightly_autocode(revue=True))
        assert pris and pris[0].endswith("-revue")

    def test_le_rapport_d_une_revue_renvoie_aux_constats_pas_a_git_apply(self):
        from autocode import bilan, mesure

        rapport = bilan.rendre_rapport(
            {"id": "REVUE-2026-01-01", "constat": "revue de maintenance",
             "origine": "revue"},
            _m(constats_ecrits=["Le cache n'est jamais purgé"],
               citations=["jarvis-core/src/exemple.py:128"]),
            mesure.SIGNALE, ["1 constat sans test"], {}, {"steps": 12}, "autocode/2026-01-01",
        )
        assert "git apply" not in rapport
        assert mesure.FICHIER_REVUE in rapport
        assert "1, 1 situé(s) par fichier:ligne" in rapport

    def test_un_verdict_signale_ne_promet_pas_un_git_apply_dans_le_chat(self, monkeypatch):
        """Accepter une revue, c'est l'avoir lue — il n'y a pas de patch à appliquer."""
        import autocode

        monkeypatch.setattr(autocode, "USER_ADMINS", {"ADMIN"})
        monkeypatch.setattr(autocode.store, "patch_en_attente", lambda: {
            "constat_id": "REVUE-2026-01-01", "verdict": autocode.mesure.SIGNALE,
            "dossier": "autocode/2026-01-01",
        })
        monkeypatch.setattr(autocode.store, "trancher", lambda *a: True)

        reponse = autocode.handle_autocode_command(
            "accepte le patch REVUE-2026-01-01", "ADMIN"
        )
        assert "git apply" not in reponse
        assert "autocode/2026-01-01" in reponse


class TestCycleRobuste:
    """Le job planifié n'a personne pour rattraper une exception : Redis indisponible
    ferait disparaître le cycle sans un mot."""

    def test_une_panne_de_magasin_rend_un_compte_rendu(self, monkeypatch):
        import asyncio

        import autocode

        def _tombe():
            raise ConnectionError("magasin injoignable")

        monkeypatch.setattr(autocode, "AUTOCODE_ENABLED", True)
        monkeypatch.setattr(autocode, "AGENT_ENABLED", True)
        monkeypatch.setattr(autocode.store, "patch_en_attente", _tombe)

        rendu = asyncio.run(autocode.run_nightly_autocode(dry_run=True))
        assert rendu["lance"] is False
        assert "ConnectionError" in rendu["motif"]

    def test_un_interrupteur_ferme_court_circuite_tout(self, monkeypatch):
        import asyncio

        import autocode

        monkeypatch.setattr(autocode, "AUTOCODE_ENABLED", False)
        assert asyncio.run(autocode.run_nightly_autocode())["lance"] is False

    def test_les_appels_de_cadrage_ont_leur_propre_journal(self, monkeypatch):
        """Sans ça, choisir un constat et rédiger le rapport tombaient dans prompts.log,
        au milieu du trafic de chat — alors que la boucle qu'ils encadrent écrit dans
        agent-prompts.log. Les deux moitiés d'un cycle dans deux fichiers sans rapport."""
        import asyncio

        import autocode
        from llm.local import _AUTOCODE_PROMPTS_LOG_PATH, _cycle_journal

        vus = []

        async def _espion(dry_run, revue=False, perimetre=""):
            vus.append(_cycle_journal.get())
            return {"lance": False, "motif": "espion"}

        monkeypatch.setattr(autocode, "_cycle", _espion)
        asyncio.run(autocode.run_nightly_autocode(dry_run=True))

        assert vus == [_AUTOCODE_PROMPTS_LOG_PATH]
        assert _cycle_journal.get() is None, "le journal doit être rendu après le cycle"

    def test_le_journal_est_rendu_meme_sur_erreur(self, monkeypatch):
        """Un journal laissé posé détournerait ensuite le trafic de chat."""
        import asyncio

        import autocode
        from llm.local import _cycle_journal

        async def _tombe(dry_run):
            raise RuntimeError("panne")

        monkeypatch.setattr(autocode, "_cycle", _tombe)
        asyncio.run(autocode.run_nightly_autocode(dry_run=True))
        assert _cycle_journal.get() is None

    @pytest.mark.parametrize("statut", ["cancelled", "failed", "interrupted"])
    def test_une_tache_non_terminee_ne_produit_aucun_verdict(self, monkeypatch, statut):
        """Mesurer une tâche annulée rendrait « rien trouvé » sur un diff vide, et ce
        verdict poserait un cooldown de 30 jours sur un constat que personne n'a examiné."""
        import asyncio

        import autocode

        pose = []
        task = {"id": "t1", "workspace": "/tmp/x", "user_code": "A", "status": statut}
        monkeypatch.setattr(autocode.chantier, "lancer", _async(task))
        monkeypatch.setattr(autocode.chantier, "attendre", _async(task))
        monkeypatch.setattr(autocode.chantier, "nettoyer", _async(None))
        monkeypatch.setattr(autocode.store, "poser_cooldown", lambda c: pose.append(c))
        monkeypatch.setattr(autocode.store, "journaliser", lambda e: pose.append("journal"))

        rendu = asyncio.run(autocode._executer("A", {"id": "C1", "constat": "x"}, [], []))
        assert rendu["motif"] == statut
        assert pose == [], "ni cooldown ni journal sur une tâche non terminée"


def _async(valeur):
    async def _f(*a, **k):
        return valeur
    return _f


# ── Décision humaine — le chemin de retour ───────────────────────────────────


class TestCommandeDecision:
    """Sans ce chemin, on n'a pas ajouté une boucle mais un émetteur : le cycle
    reproposerait indéfiniment ce qui vient d'être écarté."""

    @pytest.fixture
    def commande(self, monkeypatch):
        import autocode

        tranches = []
        en_vol = {"constat_id": "SIG-a1b2c3d4", "constat": "un constat",
                  "verdict": CORRIGE, "dossier": "/tmp/autocode/2026-09-15-SIG-a1b2c3d4"}
        monkeypatch.setattr(autocode.store, "patch_en_attente", lambda: en_vol)
        monkeypatch.setattr(
            autocode.store, "trancher",
            lambda cid, dec: (tranches.append((cid, dec)), True)[1],
        )
        monkeypatch.setattr(autocode, "USER_ADMINS", {"ADMIN1"})
        return autocode.handle_autocode_command, tranches

    def test_un_message_ordinaire_n_est_pas_une_commande(self, commande):
        handle, _ = commande
        assert handle("il fait beau aujourd'hui", "ADMIN1") is None
        assert handle("explique-moi ce patch de sécurité linux", "ADMIN1") is None

    def test_accepter_tranche_en_acceptation(self, commande):
        handle, tranches = commande
        assert "SIG-a1b2c3d4" in handle("accepte le patch SIG-a1b2c3d4", "ADMIN1")
        assert tranches == [("SIG-a1b2c3d4", "accepte")]

    def test_rejeter_tranche_en_rejet(self, commande):
        handle, tranches = commande
        handle("rejette le patch SIG-a1b2c3d4", "ADMIN1")
        assert tranches == [("SIG-a1b2c3d4", "rejete")]

    def test_l_id_est_insensible_a_la_casse(self, commande):
        """Le message est passé en minuscules, pas les identifiants."""
        handle, tranches = commande
        handle("Accepte le patch sig-A1B2C3D4", "ADMIN1")
        assert tranches == [("SIG-a1b2c3d4", "accepte")]

    def test_un_id_qui_ne_correspond_pas_ne_tranche_rien(self, commande):
        handle, tranches = commande
        assert "SIG-a1b2c3d4" in handle("accepte le patch SIG-99999999", "ADMIN1")
        assert tranches == []

    def test_un_id_manquant_ne_tranche_rien(self, commande):
        handle, tranches = commande
        assert "identifiant" in handle("accepte le patch", "ADMIN1")
        assert tranches == []

    def test_un_non_administrateur_ne_tranche_rien(self, commande):
        handle, tranches = commande
        assert "administrateur" in handle("accepte le patch SIG-a1b2c3d4", "AUTRE")
        assert tranches == []

    def test_la_consultation_ne_tranche_rien(self, commande):
        handle, tranches = commande
        assert "SIG-a1b2c3d4" in handle("montre les patchs en attente", "ADMIN1")
        assert tranches == []


# ── Purge des chantiers ──────────────────────────────────────────────────────


class TestPurgeDesChantiers:
    """Un cycle interrompu laisse deux arbres git sur le disque, une vingtaine de
    mégaoctets. Rien ne les reprenait : `git worktree prune` n'efface que les
    enregistrements dont le dossier a DISPARU, et ceux-là sont bien présents.
    """

    @pytest.fixture
    def atelier(self, tmp_path, monkeypatch):
        from autocode import chantier

        monkeypatch.setattr(chantier, "AGENT_WORKSPACE", str(tmp_path))

        def poser(task_id: str, statut: str | None) -> pathlib.Path:
            base = tmp_path / task_id
            (base / "repo").mkdir(parents=True)
            (base / "transcript.jsonl").write_text('{"event":"start"}\n', encoding="utf-8")
            return base

        taches: dict[str, str | None] = {}
        monkeypatch.setattr(
            chantier, "_git", _async_git := _faux_git(),
        )

        from agent import store as agent_store

        monkeypatch.setattr(
            agent_store, "get_task",
            lambda tid: ({"status": taches[tid]} if taches.get(tid) else None),
        )
        return chantier, poser, taches

    def test_un_chantier_de_tache_finie_est_purge(self, atelier):
        import asyncio

        chantier, poser, taches = atelier
        base = poser("t1", "done")
        taches["t1"] = "done"

        assert asyncio.run(chantier.purger_orphelins()) == 1
        assert not (base / "repo").is_dir(), "l'arbre devait être retiré"

    @pytest.mark.parametrize("statut", ["queued", "running", "interrupted"])
    def test_un_chantier_de_tache_ouverte_est_epargne(self, atelier, statut):
        """Le worker peut reprendre la tâche à cet instant : lui retirer son arbre sous les
        pieds ferait échouer une reprise par ailleurs saine."""
        import asyncio

        chantier, poser, taches = atelier
        base = poser("t2", statut)
        taches["t2"] = statut

        assert asyncio.run(chantier.purger_orphelins()) == 0
        assert (base / "repo").is_dir(), f"l'arbre d'une tâche {statut} a été détruit"

    def test_la_trace_survit_a_la_purge(self, atelier):
        """`transcript.jsonl` est ce qu'on relit pour comprendre une exécution. La purge
        porte sur les arbres, pas sur le workspace."""
        import asyncio

        chantier, poser, taches = atelier
        base = poser("t3", "done")
        taches["t3"] = "done"

        asyncio.run(chantier.purger_orphelins())
        assert (base / "transcript.jsonl").is_file()

    def test_un_workspace_sans_arbre_n_est_pas_un_chantier(self, atelier, tmp_path):
        """Une tâche humaine n'a pas de worktree : rien à purger, et surtout rien à compter."""
        import asyncio

        chantier, _, taches = atelier
        (tmp_path / "humaine").mkdir()
        (tmp_path / "humaine" / "rapport.md").write_text("x", encoding="utf-8")

        assert asyncio.run(chantier.purger_orphelins()) == 0
        assert (tmp_path / "humaine" / "rapport.md").is_file()


class TestRotationDesDossiers:
    """Le disque suit Redis : livraisons datées par leur nom, workspaces par leur tâche."""

    @pytest.fixture
    def disque(self, tmp_path, monkeypatch):
        import os

        from agent import store as agent_store
        from autocode import chantier, store

        livraisons = tmp_path / "autocode"
        workspaces = tmp_path / "agent_workspace"
        livraisons.mkdir()
        workspaces.mkdir()
        monkeypatch.setattr(chantier, "AUTOCODE_DIR", str(livraisons))
        monkeypatch.setattr(chantier, "AGENT_WORKSPACE", str(workspaces))
        monkeypatch.setattr(chantier, "AUTOCODE_RETENTION_DAYS", 30)
        monkeypatch.setattr(chantier, "_git", _faux_git())

        en_vol: dict = {}
        taches: set[str] = set()
        monkeypatch.setattr(store, "patch_en_attente", lambda: en_vol or None)
        monkeypatch.setattr(
            agent_store, "get_task", lambda tid: {"id": tid} if tid in taches else None
        )

        def livraison(age_jours: int, suffixe: str = "SIG-0") -> pathlib.Path:
            jour = datetime.now() - timedelta(days=age_jours)
            d = livraisons / f"{jour:%Y-%m-%d}-{suffixe}"
            d.mkdir()
            (d / "5-RAPPORT.md").write_text("x", encoding="utf-8")
            return d

        def workspace(task_id: str, age_jours: int) -> pathlib.Path:
            d = workspaces / task_id
            d.mkdir()
            (d / "transcript.jsonl").write_text("{}\n", encoding="utf-8")
            t = (datetime.now() - timedelta(days=age_jours)).timestamp()
            os.utime(d, (t, t))
            return d

        return chantier, livraison, workspace, en_vol, taches

    def _purger(self, chantier):
        import asyncio
        return asyncio.run(chantier.purger_anciens())

    def test_une_livraison_ancienne_est_retiree_une_recente_gardee(self, disque):
        chantier, livraison, _, _, _ = disque
        vieille, recente = livraison(31), livraison(5)

        assert self._purger(chantier)["livraisons"] == 1
        assert not vieille.exists()
        assert recente.is_dir()

    def test_la_livraison_du_patch_en_attente_est_epargnee(self, disque):
        """C'est celle que l'humain doit encore relire avant de trancher."""
        chantier, livraison, _, en_vol, _ = disque
        attente = livraison(45)
        en_vol["dossier"] = str(attente)

        assert self._purger(chantier)["livraisons"] == 0
        assert attente.is_dir()

    def test_un_nom_sans_date_n_est_pas_touche(self, disque, tmp_path):
        chantier, *_ = disque
        divers = tmp_path / "autocode" / "notes"
        divers.mkdir()

        self._purger(chantier)
        assert divers.is_dir()

    def test_un_workspace_de_tache_expiree_est_retire(self, disque):
        chantier, _, workspace, _, _ = disque
        expire = workspace("expire01", 40)

        assert self._purger(chantier)["workspaces"] == 1
        assert not expire.exists()

    def test_un_workspace_de_tache_vivante_est_garde_meme_ancien(self, disque):
        chantier, _, workspace, _, taches = disque
        vivant = workspace("vivant01", 40)
        taches.add("vivant01")

        assert self._purger(chantier)["workspaces"] == 0
        assert vivant.is_dir()

    def test_un_workspace_recent_sans_tache_est_garde(self, disque):
        """`create_task` crée le dossier avant l'enregistrement : une tâche qui naît n'a
        pas encore d'entrée Redis."""
        chantier, _, workspace, _, _ = disque
        naissant = workspace("naissant01", 0)

        assert self._purger(chantier)["workspaces"] == 0
        assert naissant.is_dir()

    def test_une_panne_redis_n_efface_rien(self, disque, monkeypatch):
        from agent import store as agent_store

        chantier, _, workspace, _, _ = disque
        ancien = workspace("ancien01", 40)

        def _panne(_tid):
            raise ConnectionError("Connection refused")
        monkeypatch.setattr(agent_store, "get_task", _panne)

        with pytest.raises(ConnectionError):
            self._purger(chantier)
        assert ancien.is_dir()


def _faux_git():
    """Doublure de `_git` : un vrai worktree demanderait un dépôt git par test.

    Elle ne retire RIEN, ce qui reproduit exactement le cas où git refuse — un dossier qui
    n'est plus un worktree enregistré. C'est le repli de `nettoyer` qui doit alors effacer
    les octets, et c'est lui que ces tests éprouvent.
    """
    async def _git(*args):
        return 0, ""
    return _git


class TestNomIndefini:
    """Un nom indéfini introduit par le correctif est un REJET, pas un motif.

    C'est le seul défaut que le reste du contrat ne peut pas voir : `compileall` ne valide
    que la syntaxe, la suite unitaire ne lève la NameError que si elle traverse la ligne
    fautive, et le test ajouté prouve la propriété visée — pas la survie du module. Un
    patch qui supprime une constante en laissant ses usages passe donc rouge→vert, suite
    verte, et casse à la première exécution.
    """

    def _mesure_parfaite(self, **extra):
        """Une mesure qui vaut `corrigé` : rien à lui reprocher par ailleurs."""
        m = {
            "fichiers_proteges": [], "compile_ok": True, "vain": False,
            "avant": mesure.ASSERTION, "apres": mesure.PASSE,
            "tests_ajoutes": ["jarvis-core/tests/test_x.py"],
            "sources_touchees": ["jarvis-core/src/x.py"],
            "lignes_source": 10, "suite_ok": True,
            "pyflakes_avant": 0, "pyflakes_apres": 0,
            "constats_ecrits": [], "citations": [],
        }
        m.update(extra)
        return m

    def test_la_mesure_de_reference_vaut_corrige(self):
        """Contrôle du banc : sans nom indéfini, cette mesure passe."""
        assert mesure.verdict(self._mesure_parfaite())[0] == mesure.CORRIGE

    def test_un_nom_indefini_fait_rejeter(self):
        v, motifs = mesure.verdict(self._mesure_parfaite(noms_indefinis=["_JOURNAL"]))
        assert v == mesure.REJETE
        assert any("_JOURNAL" in m for m in motifs)

    def test_une_hausse_de_signalements_sans_nom_indefini_ne_rejette_pas(self):
        """Un import devenu inutile laisse le code s'exécuter : c'est un motif, pas un
        refus. Sans cette distinction, le durcissement bloquerait des correctifs sains."""
        v, motifs = mesure.verdict(
            self._mesure_parfaite(pyflakes_avant=0, pyflakes_apres=2)
        )
        assert v == mesure.CORRIGE
        assert any("pyflakes" in m for m in motifs)

    def test_les_noms_sont_extraits_de_la_sortie_pyflakes(self):
        sortie = (
            "jarvis-core/src/a.py:99:34: undefined name '_JOURNAL'\n"
            "jarvis-core/src/a.py:100:19: undefined name '_JOURNAL'\n"
            "jarvis-core/src/b.py:3:1: 'os' imported but unused\n"
        )
        assert mesure._noms_indefinis(sortie) == {"_JOURNAL"}

    def test_un_nom_deja_indefini_avant_nest_pas_imputé_au_correctif(self):
        """Le patch répond de ce qu'il introduit, pas de ce qu'il a trouvé en arrivant."""
        sortie = "jarvis-core/src/a.py:9:1: undefined name 'DEJA_CASSE'\n"
        assert mesure._noms_indefinis(sortie) - mesure._noms_indefinis(sortie) == set()


class TestFrontiereBloquantReserve:
    """Ce qui rejette, et ce qui accompagne.

    Un rejet DÉTRUIT : le constat repart en refroidissement et le vivier devra le
    redécouvrir. Ne doit donc rejeter que ce qu'aucun relecteur ne pourrait accepter — du
    code qui ne tient pas —, plus la seule limite de sûreté. Tout jugement sur la qualité
    de la preuve ou la forme du correctif suit le patch jusqu'à l'humain.
    """

    @pytest.mark.parametrize("nom, surcharge", [
        ("compilation", {"compile_ok": False}),
        ("suite rouge", {"suite_ok": False}),
        ("fichier protégé", {"fichiers_proteges": ["jarvis-core/src/config.py"]}),
        ("nom indéfini", {"noms_indefinis": ["CONSTANTE_SUPPRIMEE"]}),
        ("preuve non isolée", {"avant": mesure.ASSERTION, "apres": mesure.ASSERTION,
                               "suite_hors_test_ok": False}),
    ])
    def test_ce_qui_rejette_encore(self, nom, surcharge):
        assert mesure.verdict(_m(**surcharge))[0] == REJETE, nom

    @pytest.mark.parametrize("nom, surcharge, trace", [
        ("correctif trop long", {"lignes_source": 9000}, "plafond"),
        ("test vain", {"vain": True}, "ne référence rien"),
        ("test non éprouvé", {"avant": None}, "éprouvé contre HEAD"),
        ("régression pyflakes", {"pyflakes_apres": 9}, "pyflakes"),
    ])
    def test_ce_qui_accompagne_desormais(self, nom, surcharge, trace):
        verdict, motifs = mesure.verdict(_m(**surcharge))
        assert verdict != REJETE, nom
        assert any(trace in x for x in motifs), f"{nom} : réserve perdue en route"

    def test_une_reserve_nest_jamais_perdue(self):
        """Une réserve qui disparaîtrait du rapport serait pire qu'un rejet : le patch
        arriverait à l'humain sans ce qui doit guider sa lecture."""
        verdict, motifs = mesure.verdict(_m(lignes_source=9000, vain=True, avant=None))
        assert verdict != REJETE
        for trace in ("plafond", "ne référence rien", "éprouvé contre HEAD"):
            assert any(trace in x for x in motifs), trace

    def test_un_bloquant_eclipse_les_reserves(self):
        """Quand le code ne tient pas, le reste n'a plus d'objet : le rapport doit dire la
        cause dure, pas la noyer dans des remarques de forme."""
        verdict, motifs = mesure.verdict(_m(compile_ok=False, lignes_source=9000, vain=True))
        assert verdict == REJETE
        assert motifs == ["la compilation échoue"]

    def test_une_reserve_nouvre_pas_un_droit_dappliquer(self):
        """La frontière déplacée ne doit pas rendre applicable ce qui n'étaye rien : un
        correctif sans preuve reste hors du jeu, réserve ou pas."""
        verdict, _ = mesure.verdict(_m(avant=mesure.PASSE, apres=mesure.PASSE))
        assert verdict not in _A_APPLIQUER


class TestParcoursDeLecture:
    """Le vivier ne se remplissait que de tracebacks et d'ajouts à la main : un module qui
    ne tombe jamais n'était jamais relu, et un vivier vide fait un cycle qui ne tourne pas.
    Le parcours ajoute le module le moins récemment examiné, au rang le plus bas.
    """

    @pytest.fixture
    def vus(self, monkeypatch):
        """État de parcours isolé, partagé entre la lecture et la pose."""
        etat = {}
        monkeypatch.setattr(constats.store, "parcours_vu", lambda: etat)
        monkeypatch.setattr(constats, "AUTOCODE_PARCOURS", True)
        return etat

    def _jours_avant(self, n):
        from datetime import datetime, timedelta, timezone

        return (datetime.now(timezone.utc) - timedelta(days=n)).isoformat()

    def test_un_module_jamais_lu_devient_candidat(self, vus):
        assert constats._depuis_le_parcours()

    def test_le_vivier_ne_contient_aucun_module_au_dela_du_plafond(self, monkeypatch):
        """L'invariant, et non la liste : au-delà du plafond `motif_exclusion` écarterait
        la cible en aval, et le parcours n'en propose qu'une."""
        import os

        from config import JARVIS_ROOT

        avant = constats._modules_candidats()
        monkeypatch.setattr(constats, "AUTOCODE_MAX_TARGET_LINES", 10)
        apres = constats._modules_candidats()

        assert len(apres) < len(avant), "le plafond abaissé doit écarter des modules"
        for chemin in apres:
            lignes = constats._lignes_du_fichier(os.path.join(JARVIS_ROOT, chemin))
            assert lignes <= 10, f"{chemin} fait {lignes} lignes"

    def test_le_parcours_ne_sarrete_pas_sur_un_module_trop_long(self, vus, monkeypatch):
        """La visite n'est posée qu'en cas de passage réel. Un module trop long proposé
        puis écarté ressortirait donc à chaque cycle, et le parcours n'avancerait plus
        jamais — c'est pourquoi il est retiré du vivier en amont.
        """
        monkeypatch.setattr(constats.store, "en_cooldown", lambda _: False)
        vrai = constats._lignes_du_fichier
        premier = constats._modules_candidats()[0]

        # Le premier module du vivier devient le seul à dépasser le plafond : sans le
        # filtre amont c'est lui que `min()` sortirait, indéfiniment.
        monkeypatch.setattr(
            constats, "_lignes_du_fichier",
            lambda c: 99_999 if c.endswith(premier) else vrai(c),
        )

        retenu = constats._depuis_le_parcours()
        assert retenu, "le parcours doit proposer un autre module, pas rien"
        assert retenu[0]["cible"][0] != premier
        assert constats.motif_exclusion(retenu[0], set()) is None

    def test_le_parcours_avance_a_chaque_visite(self, vus):
        """Sans pose de visite, le parcours rendrait le même module toutes les nuits."""
        premier = constats._depuis_le_parcours()[0]["cible"][0]
        vus[premier] = self._jours_avant(0)
        assert constats._depuis_le_parcours()[0]["cible"][0] != premier

    def test_un_module_lu_recemment_nest_plus_candidat(self, vus, monkeypatch):
        monkeypatch.setattr(constats, "AUTOCODE_PARCOURS_JOURS", 60)
        for chemin in constats._modules_candidats():
            vus[chemin] = self._jours_avant(1)
        assert constats._depuis_le_parcours() == []

    def test_un_module_lu_il_y_a_longtemps_redevient_candidat(self, vus, monkeypatch):
        monkeypatch.setattr(constats, "AUTOCODE_PARCOURS_JOURS", 60)
        for chemin in constats._modules_candidats():
            vus[chemin] = self._jours_avant(90)
        assert constats._depuis_le_parcours()

    def test_jamais_lu_passe_avant_lu_il_y_a_longtemps(self, vus):
        """Sinon le parcours tournerait sur les modules déjà vus sans jamais atteindre
        ceux qu'il n'a pas ouverts."""
        candidats = constats._modules_candidats()
        for chemin in candidats[1:]:
            vus[chemin] = self._jours_avant(9000)
        assert constats._depuis_le_parcours()[0]["cible"][0] == candidats[0]

    def test_un_horodatage_illisible_ne_bloque_pas_le_parcours(self, vus):
        for chemin in constats._modules_candidats():
            vus[chemin] = "pas une date"
        assert constats._depuis_le_parcours()

    def test_les_fichiers_proteges_sont_hors_parcours(self):
        """Ils restent lisibles sur symptôme — `motif_exclusion` les laisse passer à
        dessein. Mais une lecture préventive ne peut déboucher sur rien d'applicable."""
        assert not any(constats.est_protege(c) for c in constats._modules_candidats())

    def test_le_parcours_se_desactive(self, vus, monkeypatch):
        monkeypatch.setattr(constats, "AUTOCODE_PARCOURS", False)
        assert constats._depuis_le_parcours() == []

    def test_lidentifiant_change_a_chaque_visite(self, vus, monkeypatch):
        """Un identifiant stable serait écarté par le refroidissement de la visite
        précédente — ou retiré du vivier pour toujours si un correctif était appliqué."""
        from datetime import timedelta

        premier = constats._depuis_le_parcours()[0]["id"]
        reel = constats.datetime

        class _Demain:
            fromisoformat = reel.fromisoformat

            @staticmethod
            def now(tz=None):
                return reel.now(tz) + timedelta(days=1)

        monkeypatch.setattr(constats, "datetime", _Demain)
        assert constats._depuis_le_parcours()[0]["id"] != premier

    def test_une_lecture_de_controle_passe_apres_un_symptome(self, vus, monkeypatch):
        """La règle qui protège le dispositif : un défaut observé ne doit jamais céder son
        créneau à une lecture préventive."""
        monkeypatch.setattr(constats, "_depuis_tracebacks", lambda t: [{
            "id": "MAIN-reel", "constat": "défaut observé", "cible": [],
            "notes": "", "origine": "journal", "poids": 3,
        }])
        monkeypatch.setattr(constats, "_a_la_main", list)
        monkeypatch.setattr(constats.store, "cibles_appliquees", set)
        monkeypatch.setattr(constats.store, "en_cooldown", lambda i: False)
        eligibles, _ = constats.recueillir()
        assert eligibles[0]["id"] == "MAIN-reel"
        assert eligibles[-1]["id"].startswith("SCAN-")

    def test_la_lecture_de_controle_est_marquee_pour_le_choix(self, vus):
        """Sans marque, le choix juge une lecture préventive au critère d'un symptôme — et
        la première nuit, il a rendu `null` en disant « l'état du système est stable ». Or
        c'est précisément l'état dans lequel une lecture de contrôle a lieu d'être."""
        rendu = constats.rendre(constats._depuis_le_parcours())
        assert "lecture de contrôle" in rendu

    def test_le_prompt_de_choix_traite_le_cas(self):
        """La marque ne sert à rien si la consigne ne la nomme pas : la règle du `null`
        l'emporterait à nouveau."""
        from prompts import get_prompt

        regles = get_prompt("AUTOCODE_SELECT_SYSTEM")
        assert "lecture de contrôle" in regles
        assert "plancher" in regles


# ── Source : les alertes de la sonde mémoire ─────────────────────────────────

class TestSondeMemoire:
    """Un traceback ne voit qu'un mécanisme qui LÈVE. Un étage de mémoire qui cesse
    d'écrire ne lève rien, et c'est le mode de défaillance dominant de ce dépôt : le vivier
    se remplissait donc de lectures préventives tirées au hasard pendant que la sonde
    signalait le même défaut chaque matin.
    """

    @staticmethod
    def _jour(n=0):
        from datetime import timezone

        return (datetime.now(timezone.utc).date() - timedelta(days=n)).isoformat()

    @pytest.fixture
    def sonde(self, monkeypatch):
        """Remplace le relevé publié par la sonde. Rend un poseur {date: alertes}."""
        import json as _json

        def poser(par_date):
            class R:
                def hgetall(self, _cle):
                    return {
                        d: (v if isinstance(v, str) else _json.dumps(v))
                        for d, v in par_date.items()
                    }

            monkeypatch.setattr(constats, "get_redis", lambda: R())

        return poser

    _ALERTE = {
        "libelle": "Axes d'introspection",
        "valeur": "8/9 remplis",
        "alerte": "jamais remplis — affect_antecedent",
    }

    def test_une_alerte_devient_un_constat_cible(self, sonde):
        """La sonde ne connaît aucun chemin de source : c'est le rapprochement ici qui
        fait d'une alerte un constat, puisqu'un constat doit nommer un fichier."""
        sonde({self._jour(): [self._ALERTE]})
        [c] = constats._depuis_la_sonde()
        assert c["origine"] == "sonde"
        assert c["cible"] == ["jarvis-core/src/self/nightly.py"]
        assert "Axes d'introspection" in c["constat"]

    def test_le_releve_de_la_veille_est_accepte(self, sonde):
        """La sonde passe le matin, le cycle la nuit : n'accepter que la date du jour
        viderait cette source toutes les nuits."""
        sonde({self._jour(1): [self._ALERTE]})
        assert constats._depuis_la_sonde()

    def test_un_releve_perime_est_ignore(self, sonde):
        """Une alerte que plus aucun passage ne confirme ne doit pas ressusciter."""
        sonde({self._jour(30): [self._ALERTE]})
        assert constats._depuis_la_sonde() == []

    def test_un_releve_detat_ne_produit_pas_de_constat(self, sonde):
        """Un compte d'incidents ou un risque élevé ne se corrigent dans aucun fichier :
        en faire un constat enverrait l'agent chercher un bug là où il n'y a qu'une
        mesure."""
        sonde({self._jour(): [
            {"libelle": "Incidents consolidés", "valeur": "30", "alerte": "en hausse"}
        ]})
        assert constats._depuis_la_sonde() == []

    def test_un_libelle_inconnu_est_signale(self, sonde, caplog):
        """Le rapprochement se fait sur le libellé de la sonde, qui vit dans un autre
        fichier. Sans cet avertissement, un libellé renommé taris cette source en
        silence — le mode d'échec qu'on cherche précisément à supprimer."""
        sonde({self._jour(): [
            {"libelle": "Indicateur renommé", "valeur": "1", "alerte": "x"}
        ]})
        with caplog.at_level(logging.WARNING):
            assert constats._depuis_la_sonde() == []
        assert "sans cible connue" in caplog.text

    def test_un_releve_illisible_nemporte_pas_les_autres(self, sonde, caplog):
        sonde({self._jour(): [self._ALERTE], self._jour(3): "{pas du json"})
        with caplog.at_level(logging.WARNING):
            assert len(constats._depuis_la_sonde()) == 1
        assert "illisible" in caplog.text

    def test_une_sonde_injoignable_ne_leve_pas(self, monkeypatch):
        """Le vivier doit se constituer même sans Redis : une source en panne retire son
        bloc, elle n'annule pas le cycle."""
        def tombe():
            raise RuntimeError("Redis indisponible")

        monkeypatch.setattr(constats, "get_redis", tombe)
        assert constats._depuis_la_sonde() == []

    def test_le_poids_compte_les_jours_dalerte(self, sonde):
        """Même barème que les occurrences d'un traceback : un mécanisme muet depuis trois
        semaines passe avant celui qui l'est depuis la veille."""
        sonde({self._jour(n): [self._ALERTE] for n in range(3)})
        assert constats._depuis_la_sonde()[0]["poids"] == 3

    def test_lidentifiant_ne_depend_pas_du_jour(self, sonde):
        """L'indicateur est l'unité de défaut : un refus humain doit faire taire
        l'indicateur, non attendre que la date change pour revenir le lendemain."""
        sonde({self._jour(): [self._ALERTE]})
        hier = constats._depuis_la_sonde()[0]["id"]
        sonde({self._jour(1): [self._ALERTE]})
        assert constats._depuis_la_sonde()[0]["id"] == hier

    def test_une_cible_disparue_est_ecartee(self, sonde, monkeypatch, caplog):
        """Les fichiers de la table peuvent avoir été scindés ou renommés : envoyer
        l'agent lire un chemin mort consommerait le créneau sans rien pouvoir rendre."""
        monkeypatch.setitem(
            constats._CIBLES_SONDE, "Axes d'introspection",
            ("jarvis-core/src/self/module_disparu.py",),
        )
        sonde({self._jour(): [self._ALERTE]})
        with caplog.at_level(logging.WARNING):
            assert constats._depuis_la_sonde() == []
        assert "introuvables" in caplog.text

    def test_une_alerte_passe_avant_une_lecture_preventive(self, sonde, monkeypatch):
        """Un symptôme observé ne doit jamais céder le créneau à un parcours au hasard."""
        sonde({self._jour(): [self._ALERTE]})
        monkeypatch.setattr(constats, "_depuis_tracebacks", lambda _t: [])
        monkeypatch.setattr(constats, "_lire_queue", str)
        monkeypatch.setattr(constats, "_a_la_main", list)
        monkeypatch.setattr(constats.store, "cibles_appliquees", set)
        monkeypatch.setattr(constats.store, "en_cooldown", lambda _i: False)
        monkeypatch.setattr(constats, "AUTOCODE_PARCOURS", True)
        monkeypatch.setattr(constats.store, "parcours_vu", dict)

        eligibles, _ = constats.recueillir()
        assert eligibles[0]["origine"] == "sonde"
        assert eligibles[-1]["origine"] == "parcours"

    def test_un_traceback_repete_passe_avant_une_alerte(self, sonde, monkeypatch):
        """À poids égal l'exception garde la main : elle dit OÙ le code a cédé, l'alerte
        dit seulement qu'un résultat manque."""
        sonde({self._jour(): [self._ALERTE]})
        monkeypatch.setattr(constats, "_lire_queue", str)
        monkeypatch.setattr(constats, "_depuis_tracebacks", lambda _t: [{
            "id": "SIG-reel", "constat": "exception observée", "cible": [],
            "notes": "", "origine": "journal", "poids": 9,
        }])
        monkeypatch.setattr(constats, "_a_la_main", list)
        monkeypatch.setattr(constats, "AUTOCODE_PARCOURS", False)
        monkeypatch.setattr(constats.store, "cibles_appliquees", set)
        monkeypatch.setattr(constats.store, "en_cooldown", lambda _i: False)

        eligibles, _ = constats.recueillir()
        assert eligibles[0]["id"] == "SIG-reel"
        assert eligibles[1]["origine"] == "sonde"

    def test_chaque_libelle_de_la_sonde_est_connu_de_la_table(self):
        """Test de COHÉRENCE entre deux fichiers que rien ne relie : la sonde vit dans
        scripts/, la table ici. Un libellé ajouté là-bas sans cible ici n'alerterait que
        dans un journal, et seulement la nuit où il se déclenche."""
        import importlib.util
        import pathlib

        from config import JARVIS_ROOT

        chemin = pathlib.Path(JARVIS_ROOT) / "scripts" / "memory_report.py"
        spec = importlib.util.spec_from_file_location("sonde_memoire", chemin)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        # Les indicateurs rangent leur valeur du jour en passant. Un test ne doit pas
        # écrire dans l'historique de l'instance : seuls leurs LIBELLÉS sont sous test.
        module._enregistrer = lambda _nom, _valeur: None

        inconnus = []
        for fn in module.INDICATEURS:
            try:
                lignes = fn()
            except Exception:
                continue  # sonde indisponible ici : ce n'est pas l'objet du test
            for libelle, _valeur, _alerte in lignes:
                if not any(frag in libelle for frag in constats._CIBLES_SONDE):
                    inconnus.append(libelle)
        assert not inconnus, f"libellés de sonde sans cible : {inconnus}"
