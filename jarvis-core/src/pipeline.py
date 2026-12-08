"""
pipeline.py — System prompt construction, context assembly, post-analysis
==========================================================================
Extracted from main.py to keep chat() focused on HTTP I/O.

Public functions:
  build_system_prompt()                      -> str  (STATIC — KV-cache safe)
  build_dynamic_prefix(session_id,
                       user_code,
                       user_name,
                       voice_mode)           -> tuple[str, dict]
                                                (prefix, self_mem — shared with build_context)
  build_context(rag_chunks, memory_chunks, web_results, gmail_results,
                calendar_results, use_portfolio, use_self, user_code,
                self_mem)                    -> str
  post_analysis(session_id, user_code, user_msg, assistant_msg)

KV-cache strategy
─────────────────
The system message is now STATIC (SYSTEM_BASE only).  Dynamic content
(date, user name, profile/memory, opinions, voice mode) is prepended to
each user message as context.  The final user message structure is:
  [dynamic_prefix] → [assembled context] → [user question]
Question LAST = most salient for Qwen3 generation; "Contexte : ..." wrapper
prevents the model from outputting structured data (JSON) when context
contains financial or tabular information.
"""

import asyncio

from config import (
    AGENT_ENABLED,
    OPINIONS_MAX_INJECTED,
    SELF_MEMORY_PERMANENT_N,
    SELF_MEMORY_SIMILAR_N,
    USERS,
    USER_ADMINS,
    USER_CHILDREN,
    USER_CODES,
    USER_TIMEZONES,
    USER_URL_CHAR_BUDGET,
    USER_URL_MAX_CHARS,
)
from deps import (
    GOOGLE_CHAR_BUDGET,
    MEMORY_CHAR_BUDGET,
    RAG_CHAR_BUDGET,
    TOTAL_CONTEXT_BUDGET,
    WEB_CHAR_BUDGET,
)
from google_services import is_google_available
from helpers import fmt_event_time, fmt_now_fr, get_logger, rel_time_fr
from llm.client import trim_chunks
from memory import (
    build_memory_context,
    log_conversation,
    select_opinions,
)
from prompts import get_prompt
from self import (
    get_last_reflection,
    get_self_memory,
    list_pending_proposals,
)
from trading import get_portfolio_summary_text, pop_pending_alerts
from web_search import INTERNET_ERROR

logger = get_logger("jarvis-pipeline")


# ── System prompt ──────────────────────────────────────────────────────────────


def build_system_prompt(user_code: str = "") -> str:
    """
    Return the per-user system prompt:
    SYSTEM_BASE + IDENTITY + nom + profil_utilisateur.
    Token-identical across all turns for a given user → KV cache hit every time.
    Profil_utilisateur only contains constant biographical facts (family, location, job).
    Dynamic content (date, memory, projects, mood) stays in build_dynamic_prefix().

    IDENTITY sits *before* the per-user block on purpose. _lru_get_cache walks a
    token trie (fetch_nearest_cache) and reuses the longest cached prefix, so what
    matters is the prefix shared *between users*, not just across turns. Placed after
    <profil_utilisateur>, its ~770 tokens would fall on the diverging side and every
    family member would pay that prefill on their first turn — with only 4 LRU slots,
    that is a TTFT regression. Before the block, one cached entry serves everyone.
    """
    base = get_prompt("SYSTEM_BASE")
    user = USERS.get(user_code, {})
    firstname = user.get("firstname", "")
    profile: dict = user.get("profile", {})

    parts = [base, get_prompt("IDENTITY")]
    if firstname:
        parts.append(
            f"Tu parles avec {firstname}. Tutoie toujours, quelle que soit la langue du contexte injecté."
        )
    # Capacité agent : tout utilisateur reconnu, et seulement si la boucle est active.
    # Elle reste de ce côté du prompt parce que le texte porte le prénom — c'est lui qui
    # l'empêche d'aller dans SYSTEM_BASE, partagé entre tous.
    if AGENT_ENABLED and user_code in USERS:
        parts.append(get_prompt("AGENT_CAPABILITY").format(firstname=firstname or "l'utilisateur"))
    if is_google_available(user_code):
        parts.append(get_prompt("CALENDAR_CAPABILITY").format(firstname=firstname or "l'utilisateur"))

    if profile:
        fields = " — ".join(f"{k} : {v}" for k, v in profile.items() if v)
        parts.append(f"<profil_utilisateur>\n{fields}\n</profil_utilisateur>")

    # Adaptation à un mineur : en DERNIER, après <profil_utilisateur>. La consigne demande
    # d'y lire l'année de naissance pour calibrer le registre, et elle porte sur la sécurité
    # de l'interlocuteur — elle est donc placée là où rien du prompt système ne la suit.
    if user_code in USER_CHILDREN:
        parts.append(get_prompt("CHILD_GUIDANCE"))

    return "\n\n".join(parts)


def _rendre_souvenir(s: dict) -> str:
    """Une ligne de <souvenirs_jarvis>, marquée de ce qu'IDENTITY demande d'en faire.

    Le marqueur NOMME la personne avec qui le souvenir s'est formé : c'est Jarvis qui lit
    ce bloc, et il s'y adresse à la deuxième personne. « avec toi » y désignait donc Jarvis
    lui-même — vrai de tous ses souvenirs, donc sans information, et trompeur puisque la
    règle porte sur l'écart entre cette personne et l'interlocuteur du tour. Le prompt
    système dit déjà avec qui il parle ; un prénom en regard suffit à trancher.

    Nommer n'expose rien de neuf : le prénom est déjà dans le texte du souvenir et dans
    <profil_utilisateur>. Ce qui ne doit JAMAIS passer, c'est le code utilisateur, qui est
    un secret d'authentification — d'où le repli sur un libellé générique plutôt que sur la
    valeur brute de `concerne` quand elle ne correspond à personne de connu.

    `intime` est l'autre moitié : rien dans la phrase ne dit que Jarvis l'a jugée privée, et
    sans ce mot la consigne « ce que tu as jugé intime se tait par défaut » ne porte sur
    rien de lisible.
    """
    qui = USER_CODES.get(s.get("concerne") or "") or get_prompt("SOUVENIR_INCONNU")
    marques = [get_prompt("SOUVENIR_VECU_AVEC").format(qui=qui)]
    if s.get("intime"):
        marques.append(get_prompt("SOUVENIR_INTIME"))
    return f"- ({', '.join(marques)}) {s['text']}"


def build_dynamic_prefix(
    session_id: str,
    user_code: str,
    user_name: str = "",
    voice_mode: bool = False,
    user_message: str = "",
) -> tuple[str, dict]:
    """
    Build the per-turn context block prepended to the current user message.
    Contains: date/time, user name, profile/memory context, opinions, voice hint.
    Runs in a thread (I/O: Redis reads via build_memory_context / get_self_memory).

    Returns (prefix_string, self_mem) so the caller can pass self_mem to
    build_context() without triggering a second get_self_memory() Redis call.

    """
    tz = USER_TIMEZONES.get(user_code, "Europe/Paris")
    parts: list[str] = []

    self_mem = get_self_memory()

    memory_ctx = build_memory_context(
        session_id,
        user_code,
        self_mem=self_mem,
        user_message=user_message,
    )
    if memory_ctx:
        parts.append(f"<context>\n{memory_ctx}\n</context>")

    # Avis et souvenirs sont injectés à CHAQUE tour, quel que soit l'intent. Les couper
    # sur les intents utilitaires revenait à servir une réponse dépersonnalisée dès que la
    # question était pratique : ce bloc et le suivant sont ce qui distingue Jarvis d'un
    # service de météo ou d'agenda, et ils ne coûtent que quelques centaines de jetons.
    #
    # Sélection par proximité sémantique (memory.select_opinions), et AUCUNE opinion
    # quand rien ne correspond. Deux mesures, sur 261 messages réels :
    #
    #   • le recouvrement lexical ne trouvait quelque chose que sur 20 % des tours,
    #     l'embedding sur 28 %, et il attrape ce qui ne partage aucun mot ;
    #   • le repli sur `opinions[-1:]`, qui couvrait les 80 % restants, est INERTE —
    #     il ne détournait pas la réponse mais ne donnait pas non plus la « voix »
    #     qu'il promettait. ~70 tokens par tour pour rien (eval_opinions.py).
    #
    # Sans message utilisateur (chemins utilitaires), on garde la récence : il n'y a
    # rien contre quoi comparer.
    opinions = self_mem.get("opinions", [])
    if opinions:
        opinions = (
            select_opinions(opinions, user_message)
            if user_message
            else opinions[-OPINIONS_MAX_INJECTED:]
        )
    if opinions:
        ops_lines = "\n".join(f"- {o['topic']} : {o['opinion']}" for o in opinions)
        parts.append(f"<avis_jarvis>\n{ops_lines}\n</avis_jarvis>")

    # Souvenirs propres à Jarvis. Bloc distinct de <user_memories>, qui porte des faits
    # SUR l'utilisateur : ceci est du vécu, et se range avec <avis_jarvis> et
    # <etat_emotionnel_jarvis> — ce qui vient de lui.
    #
    # Aucun filtre sur `concerne` : les souvenirs sont communs, comme chez un humain.
    # Ce qu'il en dit, et à qui, relève d'IDENTITY — d'où le marqueur relatif posé par
    # `_rendre_souvenir`, sans lequel la consigne porte sur une donnée absente.
    try:
        from memory import recall_self_memories

        souvenirs = recall_self_memories(
            SELF_MEMORY_PERMANENT_N, SELF_MEMORY_SIMILAR_N, user_message
        )
        if souvenirs:
            parts.append(
                "<souvenirs_jarvis>\n"
                + "\n".join(_rendre_souvenir(s) for s in souvenirs)
                + "\n</souvenirs_jarvis>"
            )
    except Exception as exc:
        logger.debug("rappel des souvenirs propres ignoré (%s)", exc)

    if voice_mode:
        parts.append(get_prompt("VOICE_SUFFIX").strip())

    if user_code in USER_ADMINS:
        pending = list_pending_proposals()
        if pending:
            names = ", ".join(p["prompt_name"] for p in pending[:3])
            parts.append(
                f"[Rappel Jarvis] {len(pending)} proposition(s) de prompt en attente"
                f" ({names}) — dis 'montre les propositions' pour les voir."
            )

    # État de disparition mesuré (vitals). Placé avant la date, donc après le contexte
    # et les avis : c'est un fait d'arrière-plan, pas une urgence. Le bloc est vide si
    # aucune sonde n'aboutit — on n'injecte jamais un compteur inventé.
    try:
        from vitals import incr_usage, render_prompt_block, risk_scalar

        incr_usage(user_code)
        # Admins seulement, et pour une raison qui lui est propre.
        # Ce bloc porte l'âge des sauvegardes, les CVE critiques et le compte d'erreurs, et
        # le prompt d'identité ORDONNE de l'énoncer comme un fait : injecté, il ressort
        # dans la réponse, chiffres compris. C'est donc une donnée à ne pas faire descendre
        # jusqu'au modèle, pas un comportement à corriger par une consigne. `incr_usage` et
        # `set_risk` restent hors de la garde : l'usage se compte pour tout le monde, et le
        # corps subit le risque quel que soit l'interlocuteur.
        # Gardé à part : une sonde qui lève ici emporterait `set_risk`, placé après, alors
        # que le corps doit subir le risque quel que soit l'état du bloc de texte.
        if user_code in USER_ADMINS:
            try:
                bloc_vitals = render_prompt_block()
                if bloc_vitals:
                    parts.append(bloc_vitals)
            except Exception as exc:
                logger.debug("bloc vitals non rendu (%s)", exc)

        # Le corps réagit au réel : le même état de disparition qui alimente le texte pilote
        # aussi l'intensité du steering. α reste nominal à risque nul, monte quand ça se
        # dégrade. Injecté dans α, jamais dans le prompt — l'esprit lit, le corps subit.
        try:
            import steering

            steering.set_risk(risk_scalar())
        except Exception as exc:
            logger.debug("steering.set_risk ignoré (%s)", exc)
    except Exception as exc:  # jamais bloquant pour un tour de conversation
        logger.debug("vitals indisponible (%s)", exc)

    # Date at the end — closest to the user message for better temporal grounding.
    parts.append(f"Date : {fmt_now_fr(tz)}.")

    return "\n\n".join(parts), self_mem


# ── Context assembly ───────────────────────────────────────────────────────────


def build_context(
    rag_chunks: list,
    memory_chunks: list,
    web_results: list,
    gmail_results: list,
    calendar_results: list,
    use_portfolio: bool,
    use_self: bool,
    user_code: str,
    self_mem: dict | None = None,
) -> str:
    """
    Assemble all fetched context into a single string for system prompt injection.
    Returns "" when there is nothing to inject.

    self_mem — pass the dict returned by build_dynamic_prefix() to avoid a
               second get_self_memory() call when use_self is True.

    Injection priority (background → urgent):
    1. Web results       (reference material, lowest urgency)
    2. RAG documents     (personal docs, reference)
    3. Memory            (episodic background)
    4. Calendar / Gmail  (scheduled facts, recent comms)
    5. Portfolio         (current financial state)
    6. Trade alerts      (urgent, actionable)
    7. Self              (internal state — only on self-intent)
    """
    context_parts = []
    # Web section built separately — appended LAST so it has highest budget priority
    # (dropped last on overflow) and highest LLM salience (read closest to the question).
    # Internet error is still prepended (positional doesn't matter for error messaging).
    _web_section: str = ""

    # 1. WEB
    if web_results == INTERNET_ERROR:
        _web_section = (
            "<web_access>\n"
            "La connexion internet est actuellement indisponible. "
            "Informe l'utilisateur que tu ne peux pas effectuer la recherche demandée "
            "et propose-lui de réessayer plus tard.\n"
            "</web_access>"
        )
        logger.warning("web: internet unavailable — injecting error context")
    elif web_results:
        # Les liens collés sont placés en tête de web_results par le routeur de chat.
        _web_budget, _web_item_max = (
            (USER_URL_CHAR_BUDGET, USER_URL_MAX_CHARS)
            if web_results[0].get("user_url")
            else (WEB_CHAR_BUDGET, 3000)
        )
        web_selected = trim_chunks(web_results, _web_budget, text_key="body", max_item_chars=_web_item_max)
        if web_selected:
            web_lines = []
            for i, body in enumerate(web_selected):
                r = web_results[i]
                date_tag = f"[{r['date']}] " if r.get("date") else ""
                web_lines.append(f"[{date_tag}{r['title']}]\n{body}\nSource: {r['url']}")
            _web_section = "<web_results>\n" + "\n\n".join(web_lines) + "\n</web_results>"
        logger.info(
            "web recall %d/%d (budget=%d)",
            len(web_selected),
            len(web_results),
            _web_budget,
        )

    # 2. RAG
    if rag_chunks:
        rag_selected_texts = trim_chunks(rag_chunks, RAG_CHAR_BUDGET)
        if rag_selected_texts:
            rag_lines = [
                f"[Doc {chunk['source']} ({chunk['score']:.2f})]\n{chunk['text'][:800]}"
                for chunk in rag_chunks[:len(rag_selected_texts)]
            ]
            context_parts.append(
                "<documents>\n" + "\n\n".join(rag_lines) + "\n</documents>"
            )
        logger.info(
            "rag recall %d/%d (budget=%d)",
            len(rag_selected_texts),
            len(rag_chunks),
            RAG_CHAR_BUDGET,
        )

    # 3. MEMORY
    # Build timestamped copies — do NOT mutate the caller's list.
    if memory_chunks:
        stamped = [
            {**m, "text": f"({rel_time_fr(m['timestamp'])}) {m['text']}"}
            if m.get("timestamp")
            else m
            for m in memory_chunks
        ]
        # Deduplicate by normalized text — Qdrant can return the same vector twice
        # when the query matches multiple facets of the same stored sentence.
        seen_texts: set[str] = set()
        deduped: list = []
        for m in stamped:
            key = m["text"].strip().lower()[:120]
            if key not in seen_texts:
                seen_texts.add(key)
                deduped.append(m)
        before = len(stamped)
        stamped = deduped
        if before != len(stamped):
            logger.debug("memory dedup: %d → %d chunks", before, len(stamped))

        selected_memories = trim_chunks(stamped, MEMORY_CHAR_BUDGET)
        if selected_memories:
            context_parts.append(
                "<user_memories>\n" + "\n".join(selected_memories) + "\n</user_memories>"
            )
        logger.info(
            "memory recall %d/%d (budget=%d)",
            len(selected_memories),
            len(memory_chunks),
            MEMORY_CHAR_BUDGET,
        )

    # 4a. CALENDAR
    if calendar_results:
        cal_lines = []
        for evt in calendar_results:
            if evt.get("all_day"):
                line = f"{evt['start']} — {evt['summary']} [journée entière]"
            else:
                line = f"{fmt_event_time(evt['start'], user_code)} — {evt['summary']}"
            if evt.get("location"):
                line += f" ({evt['location']})"
            cal_lines.append(line)
        context_parts.append("<agenda>\n" + "\n".join(cal_lines) + "\n</agenda>")
        logger.info("calendar context: %d events injected", len(calendar_results))

    # 4b. GMAIL
    if gmail_results:
        gmail_lines = []
        total_chars = 0
        injected = 0
        for msg in gmail_results:
            entry = (
                f"De: {msg['from']} | {msg['date']}\n"
                f"Sujet: {msg['subject']}\n"
                f"{msg['snippet']}"
            )
            if total_chars + len(entry) > GOOGLE_CHAR_BUDGET:
                break
            gmail_lines.append(entry)
            total_chars += len(entry)
            injected += 1
        if gmail_lines:
            context_parts.append(
                "<emails>\n" + "\n\n".join(gmail_lines) + "\n</emails>"
            )
        logger.info(
            "gmail context: %d/%d messages injected (%d chars)",
            injected,
            len(gmail_results),
            total_chars,
        )

    # 5. PORTFOLIO
    if use_portfolio:
        portfolio_text = get_portfolio_summary_text(user_code)
        if portfolio_text:
            context_parts.append(portfolio_text)
            logger.info("portfolio context injected for %s", user_code)

    # 6. TRADE ALERTS (always checked — proactively surfaced on next message)
    try:
        pending_alerts = pop_pending_alerts(user_code)
        if pending_alerts:
            alert_lines = [f"• {a['message']} (détecté à {a['at'][:16]})" for a in pending_alerts]
            context_parts.append(
                "<market_alerts>\n" + "\n".join(alert_lines) + "\n</market_alerts>"
            )
            logger.info(
                "trade alerts injected for %s: %d alert(s)",
                user_code,
                len(pending_alerts),
            )
    except Exception as exc:
        logger.warning("Could not fetch pending trade alerts: %s", exc)

    # 7. SELF — reuse self_mem from build_dynamic_prefix if available
    if use_self:
        self_data = self_mem if self_mem is not None else get_self_memory()
        focus = self_data.get("current_focus", "")
        # `get_last_reflection` et non `get_reflection_log(1)` : la première écarte les
        # entrées d'un catalogue d'actions révolu. Le chemin brut annonçait encore en
        # conversation « Dernière action autonome : check_health », pour une action
        # supprimée.
        last_ref = get_last_reflection()
        last_action = last_ref.get("action", "none") if last_ref else "none"
        last_reason = last_ref.get("reason", "") if last_ref else ""
        goals_text = " | ".join(
            f"G{i + 1}: {g['label']}" for i, g in enumerate(self_data.get("goals", []))
        )
        pending_proposals = list_pending_proposals()

        # Vulnérabilités — CRITIQUES seules, et seulement sur intent `self`.
        #
        # Le canal CVE n'existait que pour la réflexion nocturne : à la question « tu as des
        # CVE critiques ? », le modèle n'avait aucun fait et a extrapolé (scan inventé,
        # `brew audit`, chiffres sortis de nulle part) alors que le résultat réel était en
        # cache Redis. On branche ici la MÊME source, sans rien recalculer.
        #
        # Critiques seules : ce sont les seules sur lesquelles on agit dans la journée. Les
        # hautes/moyennes se comptent en dizaines en permanence — les injecter ferait du bruit
        # de fond, exactement ce que `_cve_counts` refuse déjà côté vitals.
        #
        # DANS <internal_state>, et pas dans un bloc <vulnerabilites> voisin. Tout le contexte
        # assemblé arrive dans le tour UTILISATEUR : un tag neutre s'y lit « donnée que tu m'as
        # fournie », et le modèle a effectivement répondu « le bloc que tu m'as injecté
        # indique… ». Le nom <internal_state> est ce qui revendique la propriété du fait —
        # c'est son état, pas une pièce jointe.
        #
        # Le zéro est dit EXPLICITEMENT, avec la fraîcheur du scan ET son PÉRIMÈTRE : une
        # ligne absente se lit « aucune donnée » et rouvre la porte à l'extrapolation, alors
        # que « aucune critique, scan il y a 5h sur 4 sources » est un fait.
        #
        # Le périmètre n'est pas décoratif, il est mesuré. Sans lui, le négatif est nu — le
        # modèle lisait « rien ne m'a été signalé » et refusait d'énoncer le zéro (« mieux
        # vaut supposer qu'un trou existe »). En nommant ce qui a été scanné, il répond
        # « le scan n'a rien signalé de critique ». On donne l'ÉTENDUE, jamais les compteurs
        # de hautes/moyennes : injectés, ils ramènent le bruit qu'on écarte partout ailleurs,
        # et le format par source (`0/48/65`) s'est fait relire de travers en « 48 sur 65 ».
        vuln_ligne = ""
        try:
            from cve import get_cve, render_advice

            _cve = get_cve()
            if not _cve:
                vuln_ligne = "\nVulnérabilités : aucun scan abouti à ce jour"
            else:
                _n = _cve.get("cve_critiques", 0)
                _quand = (f", dernier scan {rel_time_fr(_cve['scanned_at'])}"
                          if _cve.get("scanned_at") else "")
                _srcs = list(_cve.get("par_source") or {})
                _ou = f" sur {len(_srcs)} sources ({', '.join(_srcs)})" if _srcs else ""
                vuln_ligne = "\nVulnérabilités : " + (
                    f"{_n} CVE critique(s) corrigeable(s) sur ma pile{_quand}{_ou}\n"
                    + render_advice()
                    if _n else f"aucune CVE critique corrigeable sur ma pile{_quand}{_ou}"
                )
        except Exception as exc:  # jamais bloquant pour un tour de conversation
            logger.debug("cve indisponible pour le bloc self (%s)", exc)

        # RELATION already injected in build_dynamic_prefix prefix — skip here
        # to avoid double injection (~80 tokens) when use_self=True.
        self_ctx = (
            f"<internal_state>\n"
            f"Objectifs : {goals_text}\n"
            f"Focus : {focus or 'pas encore défini'}\n"
            f"Dernière action autonome : {last_action}"
            + (f" — {last_reason}" if last_reason else "")
            + (
                f"\nPropositions de prompt en attente : {len(pending_proposals)}"
                " — dis 'montre les propositions' pour voir"
                if pending_proposals
                else ""
            )
            + vuln_ligne
            + "\n</internal_state>"
        )
        context_parts.append(self_ctx)
        logger.info("self context injected for %s", user_code)

    # Append web section last — highest priority: survives budget overflow and is
    # read closest to the user question (maximises LLM salience for web queries).
    if _web_section:
        context_parts.append(_web_section)

    if not context_parts:
        return ""

    # Une page collée s'ajoute au budget global au lieu de l'occuper : sinon elle évincerait
    # profil, mémoire et agenda, qui servent justement à la commenter.
    _total_budget = TOTAL_CONTEXT_BUDGET
    if _web_section and web_results[0].get("user_url"):
        _total_budget += len(_web_section)
    assembled = "\n\n".join(context_parts)
    if len(assembled) > _total_budget:
        # Drop complete sections from the front, in context_parts order (documents →
        # memory → calendar → gmail → portfolio → alerts → self), web always last —
        # instead of slicing at a char boundary: a raw cut leaves unclosed XML tags
        # that confuse Qwen3.6's context parsing.
        _original_count = len(context_parts)
        while len(context_parts) > 1 and len("\n\n".join(context_parts)) > _total_budget:
            context_parts.pop(0)
        assembled = "\n\n".join(context_parts)
        logger.warning(
            "Context over global budget (%d chars): dropped %d section(s) — consider raising TOTAL_CONTEXT_BUDGET",
            _total_budget,
            _original_count - len(context_parts),
        )
    return assembled


# ── Post-response analysis ─────────────────────────────────────────────────────


async def post_analysis(
    session_id: str, user_code: str, user_msg: str, assistant_msg: str
) -> None:
    """Log the exchange immediately after each response. Non-blocking, no LLM.

    LLM analysis (fact extraction, importance scoring, Qdrant vectorisation)
    is handled by the scheduled job analyse_recent_conversations() every 30 min.
    This keeps post_analysis at ~5 ms and completely eliminates _infer_lock
    contention on the next user request.
    """
    try:
        await asyncio.to_thread(
            log_conversation,
            user_code=user_code,
            session_id=session_id,
            user_msg=user_msg,
            assistant_msg=assistant_msg,
            # mood/topics/importance left at defaults — filled by scheduled analysis
        )
    except Exception as e:
        logger.error("post_analysis error: %s", e)
