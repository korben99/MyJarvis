"""Prompt système : les blocs conditionnels par utilisateur.

Ce qui est gardé ici, c'est le CONDITIONNEMENT, pas le texte des consignes. Un bloc
réservé à une catégorie d'utilisateurs est un bloc dont personne ne voit l'absence :
servi à tous, il annonce une capacité ou une adaptation qui n'a pas lieu d'être ;
servi à personne, il disparaît en silence — c'est exactement ce qui est arrivé à
AGENT_CAPABILITY, appelé par le pipeline sans constante derrière.
"""

import pipeline
from prompts import get_prompt


class TestConsigneEnfant:
    """`"enfant": true` dans users_list.json → CHILD_GUIDANCE dans le prompt système."""

    def test_un_enfant_recoit_la_consigne(self):
        prompt = pipeline.build_system_prompt("CHLOE4")
        assert get_prompt("CHILD_GUIDANCE") in prompt

    def test_un_adulte_ne_la_recoit_pas(self):
        assert get_prompt("CHILD_GUIDANCE") not in pipeline.build_system_prompt("ALICE1")

    def test_un_code_inconnu_ne_la_recoit_pas(self):
        assert get_prompt("CHILD_GUIDANCE") not in pipeline.build_system_prompt("")

    def test_la_consigne_suit_le_profil(self):
        """La consigne demande de calibrer le registre sur l'année de naissance, qui n'est
        lisible que dans <profil_utilisateur>. Le bloc doit donc être servi avec elle."""
        prompt = pipeline.build_system_prompt("CHLOE4")
        assert "<profil_utilisateur>" in prompt
        assert prompt.index("<profil_utilisateur>") < prompt.index(
            get_prompt("CHILD_GUIDANCE")
        )


class TestEmbedRouteDefereWeb:
    """Après un tour précédent, un `web` du fast-path part au routeur LLM — seul à voir
    l'antécédent qu'une web_query doit nommer. Les autres décisions restent au fast-path,
    et une décision écartée n'est pas journalisée."""

    @staticmethod
    def _resultat(web: bool):
        from llm.router import RouterResult
        return RouterResult(
            use_memory=not web, use_rag=False, use_web=web, use_weather=False,
            use_gmail=False, use_calendar=False, use_briefing=False, use_self=False,
            use_portfolio=False, gmail_query="", calendar_days=7,
        )

    def _router(self, monkeypatch, web: bool):
        from llm import embed_router
        journal = []
        monkeypatch.setattr(embed_router, "_embed_route", lambda m, g=True: self._resultat(web))
        monkeypatch.setattr(embed_router, "_log_routing_sample",
                            lambda *a, **k: journal.append(a))
        return embed_router.embed_route, journal

    def test_web_apres_un_tour_est_defere_sans_trace(self, monkeypatch):
        route, journal = self._router(monkeypatch, web=True)
        assert route("et en occasion ?", last_jarvis="réponse précédente") is None
        assert journal == []

    def test_web_en_ouverture_reste_au_fast_path(self, monkeypatch):
        route, journal = self._router(monkeypatch, web=True)
        assert route("cours du bitcoin", last_jarvis=None).use_web
        assert len(journal) == 1

    def test_autre_intent_apres_un_tour_reste_au_fast_path(self, monkeypatch):
        route, journal = self._router(monkeypatch, web=False)
        assert route("merci", last_jarvis="réponse précédente").use_memory
        assert len(journal) == 1
