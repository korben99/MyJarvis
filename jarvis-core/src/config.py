import json
import logging
import os
import pathlib
import subprocess

from dotenv import load_dotenv

# Chemin du .env déduit de la position de ce fichier, et surchargeable par
# JARVIS_ENV_FILE. Il était codé en dur sur /opt/jarvis : toute autre installation lisait
# donc la configuration d'un dépôt qui n'était pas le sien, et la suite de tests chargeait
# le .env de production — clés réelles et interrupteurs de l'exploitant compris.
_ENV_FILE = os.getenv(
    "JARVIS_ENV_FILE",
    str(pathlib.Path(__file__).resolve().parents[2] / ".env"),
)
load_dotenv(_ENV_FILE)

logger = logging.getLogger("jarvis-config")


# ── Version déployée ─────────────────────────────────────────────────────────
# Résolue au chargement du module, et jamais rafraîchie ensuite : le serveur ne recharge
# pas à chaud, donc la seule valeur exploitable est celle du code en mémoire. Un /status
# qui annonce encore le tag précédent après un déploiement dénonce un redémarrage qui n'a
# pas eu lieu — c'est précisément ce qu'on veut pouvoir lire.
#
# `git describe` plutôt qu'un numéro écrit dans un fichier : son suffixe `-dirty` distingue
# un tag déployé tel quel d'un tag retouché à la main, et son suffixe de distance signale
# un déploiement en avance sur le dernier tag. Un fichier de version ne dit ni l'un ni
# l'autre, il dit ce qu'on y a écrit.
def _version_deployee() -> str:
    racine = pathlib.Path(__file__).resolve().parents[2]
    try:
        res = subprocess.run(
            ["git", "describe", "--tags", "--always", "--dirty"],
            cwd=racine,
            capture_output=True,
            text=True,
            timeout=5,
        )
    except (OSError, subprocess.SubprocessError):
        # git absent, ou dépôt récupéré en archive : l'API doit démarrer quand même.
        return "inconnue"
    if res.returncode != 0:
        return "inconnue"
    return res.stdout.strip() or "inconnue"


JARVIS_VERSION = _version_deployee()

# ── Shared OpenAI credentials (fallback for any tier not explicitly configured) ──
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY", "")
OPENAI_API_URL = os.getenv(
    "OPENAI_API_URL", os.getenv("OPENAI_URL", "https://api.openai.com/v1")
)

# ── Tier 1 — Router model (fast, cheap intent classifier) ─────────────────
# Now:    GPT-4.1-nano          → set nothing, uses OPENAI credentials
# Future: Qwen3-7B via mlx-lm  → set ROUTER_API_URL + ROUTER_API_KEY + ROUTER_MODEL
# Disable LLM router entirely:   set ROUTER_MODEL=""  (falls back to embedding router)
ROUTER_API_URL = os.getenv("ROUTER_API_URL") or OPENAI_API_URL
ROUTER_API_KEY = os.getenv("ROUTER_API_KEY") or OPENAI_API_KEY
ROUTER_MODEL = os.getenv(
    "ROUTER_MODEL", "gpt-4.1-nano"
)  # empty string intentionally disables LLM router
ROUTER_TIMEOUT = float(os.getenv("ROUTER_TIMEOUT") or "6")
# Taille de <last_jarvis> vue par le routeur (début + fin, voir llm/router.py). Elle fait
# partie de la distribution d'entraînement du LoRA : la changer sans réentraîner place le
# routeur hors de ce qu'il a appris. Le v3 n'a vu aucun <last_jarvis> ; le v4 est entraîné
# à 2000 (RouterData/build_dataset_v4.py lit cette valeur).
ROUTER_LAST_JARVIS_CHARS = int(os.getenv("ROUTER_LAST_JARVIS_CHARS") or "600")

# ── Tier 2 — Primary model (standard chat, trading, briefing, self-reflection) ──
# Now:    GPT-4o-mini              → set nothing, uses OPENAI credentials
PRIMARY_MODEL = os.getenv("PRIMARY_MODEL", "gpt-4o-mini")
PRIMARY_API_URL = os.getenv("PRIMARY_API_URL") or OPENAI_API_URL
PRIMARY_API_KEY = os.getenv("PRIMARY_API_KEY") or OPENAI_API_KEY
PRIMARY_TIMEOUT = float(os.getenv("PRIMARY_TIMEOUT") or "120")

# ── Tier 3 — Reasoning model (complex queries only, cloud-gated) ─────────
# Only reached when the router sets use_reasoning=True.
REASONING_MODEL = os.getenv("REASONING_MODEL") or PRIMARY_MODEL
REASONING_API_URL = os.getenv("REASONING_API_URL") or OPENAI_API_URL
REASONING_API_KEY = os.getenv("REASONING_API_KEY") or OPENAI_API_KEY

# ── Vision model (image description — first stage of two-stage pipeline) ──
# Set to a vision-capable model (Qwen2.5-VL, gpt-4o, gpt-5.1, …).
# Leave empty to disable image support (images will be ignored with a warning).
VISION_MODEL = os.getenv("VISION_MODEL", "mlx-community/Qwen2.5-VL-7B-Instruct-4bit")
VISION_API_URL = os.getenv("VISION_API_URL") or OPENAI_API_URL
VISION_API_KEY = os.getenv("VISION_API_KEY") or OPENAI_API_KEY
VISION_TIMEOUT = float(os.getenv("VISION_TIMEOUT") or "60")

# ── Ninja-patch chat template (Qwen3.6 only) ─────────────────────────────
# Chemin local du fichier chat_template.optional.jinja téléchargé depuis HF.
# Téléchargement : voir scripts/download_models.py (section TEMPLATES).
# Remplace le chat_template par défaut du tokenizer Qwen3.6 :
#   enable_thinking=False → aucun tag <think> (vs standard : <think>\n\n</think>\n\n)
# Configurable via env QWEN36_NINJA_TEMPLATE pour pointer vers un autre chemin.
# Ne s'applique qu'à Qwen3.6 (is_qwen36) : le fichier est lié à ce tokenizer précis.
QWEN36_NINJA_TEMPLATE = os.getenv(
    "QWEN36_NINJA_TEMPLATE",
    "/opt/jarvis/models/templates/qwen36_ninja.jinja",
)

# ── Familles Qwen3 à architecture hybride ────────────────────────────────
# Marqueurs de version reconnus par is_qwen3_hybrid(). Surchargeable par env
# (liste séparée par des virgules) pour accueillir une génération suivante sans
# toucher au code — la seule condition est qu'elle partage l'architecture.
QWEN3_HYBRID_VERSIONS = tuple(
    v.strip().lower()
    for v in os.getenv("QWEN3_HYBRID_VERSIONS", "qwen3.5,qwen3.6,qwen3.8").split(",")
    if v.strip()
)

# Effort de réflexion pour Qwen3.8 (template qwen3_8 : low / medium / xhigh).
# Vide = on ne passe pas le kwarg, le modèle applique son propre défaut (xhigh).
# À budget de réflexion constant, xhigh se fait couper par ThinkingBudgetProcessor
# plus souvent : passer à "medium" si les réponses arrivent tronquées après bascule.
QWEN38_REASONING_EFFORT = os.getenv("QWEN38_REASONING_EFFORT", "").strip().lower()
if QWEN38_REASONING_EFFORT and QWEN38_REASONING_EFFORT not in ("low", "medium", "xhigh"):
    logger.warning(
        "QWEN38_REASONING_EFFORT=%r invalide (low|medium|xhigh) — ignoré",
        QWEN38_REASONING_EFFORT,
    )
    QWEN38_REASONING_EFFORT = ""

# ── Local LLM mode — Apple Silicon / mlx-lm (M4 Pro) ─────────────────────
# Activé par LLM_LOCAL=yes dans .env.
# Écrase Router et Primary pour pointer vers les serveurs mlx-lm locaux.
LLM_LOCAL = os.getenv("LLM_LOCAL", "").lower() in ("yes", "true", "1")

if LLM_LOCAL:
    # Mode import direct MLX — pas de serveurs HTTP mlx-lm.
    # helpers.py route vers call_llm_local / call_llm_local_async directement.
    # Les API_URL / API_KEY ne sont pas utilisées pour l'inférence en mode local.
    # Stock default — downloadable by scripts/download_models.py out of the box.
    # A custom LoRA-fine-tuned router (see scripts/router_lora_adapterv1.py) is a
    # later optional upgrade, not required for a working install.
    ROUTER_MODEL = os.getenv(
        "ROUTER_MODEL_LOCAL", "mlx-community/Qwen2.5-1.5B-Instruct-4bit"
    )
    PRIMARY_MODEL = os.getenv(
        "PRIMARY_MODEL_LOCAL", "spicyneuron/Qwen3.6-35B-A3B-MLX-5.4bit"
    )
    REASONING_MODEL = os.getenv("REASONING_MODEL_LOCAL") or PRIMARY_MODEL
    VISION_MODEL = os.getenv(
        "VISION_MODEL_LOCAL", "lmstudio-community/Qwen3-VL-8B-Instruct-MLX-5bit"
    )
    logger.info(
        "Mode LLM local activé (import direct MLX) — router: %s  primary: %s  vision: %s (local)",
        ROUTER_MODEL,
        PRIMARY_MODEL,
        VISION_MODEL,
    )


# True when mlx_vlm local inference is active for image description.
VISION_LOCAL = LLM_LOCAL and bool(VISION_MODEL)

# Vision native : VISION_MODEL_LOCAL identique à PRIMARY_MODEL_LOCAL → le modèle principal
# lit lui-même les images, ses poids vision greffés sur ceux déjà chargés (llm/local.py,
# _load_vlm). Tout autre nom garde le pipeline à deux étages (description par un VLM
# séparé, injectée en texte), seul utilisable avec un modèle principal sans vision.
VISION_NATIVE = VISION_LOCAL and VISION_MODEL == PRIMARY_MODEL


# ── Model compatibility helpers ───────────────────────────────────────────
def is_qwen(model: str) -> bool:
    """True for Qwen models served locally via mlx-lm or Ollama."""
    return "qwen" in (model or "").lower()


def is_qwen25(model: str) -> bool:
    """True for Qwen2.5.x models — no thinking mode, deterministic JSON output."""
    m = (model or "").lower()
    return "qwen2.5" in m or "qwen25" in m


def is_qwen3(model: str) -> bool:
    """True for Qwen3.x models — supports enable_thinking + thinking_budget in apply_chat_template.
    llm_local._build_prompt catches TypeError if a kwarg isn't available (e.g. old tokenizer version
    or Qwen3.5 open-source where thinking_budget is Alibaba Cloud API only)."""
    return "qwen3" in (model or "").lower()


def is_qwen3_hybrid(model: str) -> bool:
    """True for the Qwen3 "hybrid" generations (3.5 / 3.6 / 3.8 — same architecture).

    Subset of is_qwen3() — always check is_qwen3_hybrid() BEFORE is_qwen3() to avoid
    shadowing. Ces générations partagent (source : ms-swift, template qwen3_5/3_6/3_8)
    une architecture identique, d'où un comportement commun côté inférence :
      - Profil d'échantillonnage dédié (temp_think=1.0 vs 0.6 pour Qwen3 de base).
      - Attention hybride full/linear → ArraysCache non trimmable, cf. llm/local.py:62.
      - Aucun support de <budget_remaining> : le budget de réflexion n'est pas piloté
        par le template mais par ThinkingBudgetProcessor, au niveau des logits.

    La liste est surchargeable par env (QWEN3_HYBRID_VERSIONS) pour accueillir une
    génération suivante sans changement de code.
    """
    m = (model or "").lower()
    return any(v in m for v in QWEN3_HYBRID_VERSIONS)


def is_qwen36(model: str) -> bool:
    """True specifically for Qwen3.6.x models (e.g. spicyneuron/Qwen3.6-35B-A3B-MLX-*).

    Portée volontairement étroite : ne sert plus qu'à décider de l'application du ninja
    patch, qui est un fichier Jinja lié au tokenizer 3.6 précis (QWEN36_NINJA_TEMPLATE).
    Pour tout trait de comportement partagé par la génération, utiliser is_qwen3_hybrid().
    """
    return "qwen3.6" in (model or "").lower()


def is_qwen38(model: str) -> bool:
    """True for Qwen3.8.x models (Qwen3.8-27B, Qwen3.8-35B-A3B, Qwen3.8-2.4T-A95B).

    Sous-ensemble de is_qwen3_hybrid(). Deux écarts vs 3.5/3.6, documentés par le
    template qwen3_8 de ms-swift :
      - `reasoning_effort` accepté : xhigh (défaut modèle) / medium / low.
        Voir QWEN38_REASONING_EFFORT — xhigh produit des blocs de réflexion nettement
        plus longs, qui se feront couper par ThinkingBudgetProcessor aux budgets actuels.
      - Le contenu de réflexion des tours passés est conservé par défaut au rendu.
        Sans effet ici : l'historique Jarvis ne stocke que des réponses déjà nettoyées
        de leur bloc <think>.
    """
    return "qwen3.8" in (model or "").lower()


def is_hermes(model: str) -> bool:
    """True for NousResearch Hermes models (Llama base, purpose-built structured output).
    No thinking mode; optimal at temperature=0 with no repetition/frequency penalty."""
    return "hermes" in (model or "").lower()


# ══════════════════════════════════════════════════════════════════════════
#  LLM BUDGETS — token budgets et timeouts
#
#  ThinkingBudgetProcessor (llm_local.py) force </think> via logits après exactement
#  THINKING_BUDGET_* tokens — hard cut avec phase soft (boost progressif sur les 10%
#  finaux). La valeur est précise : un budget trop court tronque le raisonnement.
#
#  Timeout formula : max_tokens / TOKEN_SPEED_TPS * TIMEOUT_MARGIN
#  llm_timeout(n) applique cette formule avec un plancher à 10 s.
# ══════════════════════════════════════════════════════════════════════════

# ── Vitesse de génération (mesurée, MLX + queue lock, conservateur) ──────
TOKEN_SPEED_TPS = float(os.getenv("TOKEN_SPEED_TPS", "50"))  # tok/s
TIMEOUT_MARGIN = float(os.getenv("TIMEOUT_MARGIN", "1.3"))  # marge sécurité


def llm_timeout(max_tokens: int) -> float:
    """Timeout en secondes pour un appel LLM local, plancher à 10 s."""
    return max(10.0, max_tokens / TOKEN_SPEED_TPS * TIMEOUT_MARGIN)


# ── no_think — output seul, pas de bloc think ────────────────────────────
MAX_TOKENS_TINY = int(os.getenv("MAX_TOKENS_TINY", "80"))  # ticker, query rewriter
MAX_TOKENS_SHORT = int(os.getenv("MAX_TOKENS_SHORT", "300"))  # router, normalize, judge
MAX_TOKENS_COMPACT = int(
    os.getenv("MAX_TOKENS_COMPACT", "600")
)  # push, cleaning, consolidate
MAX_TOKENS_MEDIUM = int(
    os.getenv("MAX_TOKENS_MEDIUM", "1000")
)  # analyzer, reflection, alerts
MAX_TOKENS_NO_THINK = int(
    os.getenv("MAX_TOKENS_NO_THINK", "1500")
)  # chat simple, nightly self
MAX_TOKENS_BRIEFING = int(os.getenv("MAX_TOKENS_BRIEFING", "3000"))  # briefing assembly

# ── think — THINKING_BUDGET_* + headroom réponse ────────────────────────
# Le ThinkingBudgetProcessor coupe le think exactement à THINKING_BUDGET_* tokens.
# max_tokens doit toujours > thinking_budget + taille_réponse_attendue.
THINKING_BUDGET_COMPACT = int(
    os.getenv("THINKING_BUDGET_COMPACT", "1024")
)  # classification, décision binaire
THINKING_BUDGET_MEDIUM = int(
    os.getenv("THINKING_BUDGET_MEDIUM", "2048")
)  # raisonnement modéré
THINKING_BUDGET_DEEP = int(
    os.getenv("THINKING_BUDGET_DEEP", "4000")
)  # créativité, analyse longue

MAX_TOKENS_THINK_MEDIUM = THINKING_BUDGET_MEDIUM + 3000  # trading thresholds
MAX_TOKENS_REASONING = int(
    os.getenv("MAX_TOKENS_REASONING", "10000")
)  # refine_prompt, chat reasoning

# ── Hard cap (kill switch runaway — indépendant des budgets ci-dessus) ───
MAX_TOKENS_HARD_CAP = int(os.getenv("MAX_TOKENS_HARD_CAP", "16000"))

# Sentinel température : None = utilise le profil du modèle (défini dans llm_local._model_profile).
# Passer 0.0 signifie greedy réel. Passer une valeur >0 signifie température explicite.
DEFAULT_TEMP: float | None = None

# ── Historique conversationnel (chat.py) ─────────────────────────────────
HIST_CONV_TOKEN_BUDGET = int(os.getenv("HIST_CONV_TOKEN_BUDGET", "1000"))
SESSION_SUMMARY_TOKENS = int(os.getenv("SESSION_SUMMARY_TOKENS", "600"))
HIST_CONV_SUMMARIZE_THRESHOLD = int(os.getenv("HIST_CONV_SUMMARIZE_THRESHOLD", "1500"))
PROFILE_NARRATIVE_TOKENS = int(os.getenv("PROFILE_NARRATIVE_TOKENS", "600"))

# ThinkingBudgetProcessor : activé via USE_THINKING_BUDGET_PROCESSOR=yes
USE_THINKING_BUDGET_PROCESSOR = (
    os.getenv("USE_THINKING_BUDGET_PROCESSOR", "no").lower() == "yes"
)


def tokens_param(model: str) -> str:
    """
    Return the correct token-limit parameter name for the model.
    OpenAI o1/o3/gpt-5.x require 'max_completion_tokens'.
    All others (gpt-4o, Qwen via mlx-lm, Gemini-compat, etc.) use 'max_tokens'.

    Usage: json={..., **{tokens_param(REASONING_MODEL): 512}, ...}
    """
    _needs_completion = ("o1-", "o3-", "gpt-5", "gpt-4.5")
    return (
        "max_completion_tokens"
        if any(x in (model or "") for x in _needs_completion)
        else "max_tokens"
    )


# ── External search APIs ──────────────────────────────────────────────────
# Tavily: primary web search backend (designed for LLM agents).
# Leave empty to disable — DDG deep pipeline is used as fallback.
TAVILY_API_KEY = os.getenv("TAVILY_API_KEY", "")

# ── Infrastructure ────────────────────────────────────────────────────────
REDIS_URL = os.getenv("REDIS_URL", "redis://redis:6379")
QDRANT_URL = os.getenv("QDRANT_URL", "http://qdrant:6333")
QDRANT_COLLECTION = os.getenv("QDRANT_COLLECTION", "open-webui_knowledge")
QDRANT_MEMORY_COLLECTION = os.getenv("QDRANT_MEMORY_COLLECTION", "jarvis_memory")
RAG_TOP_K = int(os.getenv("RAG_TOP_K", os.getenv("QDRANT_TOP_K", "8")))
# Seuil de l'ÉTAPE 1 du RAG : score sémantique minimal pour qu'un document soit adopté
# comme cible (rag.py, repli sémantique global). C'est le seul vrai verrou de la chaîne —
# une fois un document adopté, l'étape 2 rend toujours des extraits, y compris par son
# repli à score_threshold=0.0.
#
# Relevé de 0.40 à 0.55, sur mesure et non au jugé. À 0.40, la requête
# « Zero Bytes » (renseignement) adoptait une facture de piscine à 0.41 et injectait ses
# extraits dans le contexte. Sur cette base : hors sujet plafonne à 0.41-0.52, une vraie
# correspondance monte à 0.72-0.73. 0.55 sépare les deux avec de la marge des deux côtés.
#
# Effet de bord à surveiller : une question légitime mais formulée de loin peut désormais
# ne plus trouver de document du tout. Repasser à 0.4 par env si le rappel se dégrade.
RAG_SCORE_THRESHOLD = float(os.getenv("RAG_SCORE_THRESHOLD", "0.55"))
OWUI_MAX_DOC_CHARS = int(os.getenv("OWUI_MAX_DOC_CHARS", "80000"))

# Plafond d'une requête entrante, en caractères, appliqué AVANT tout travail GPU sur les
# routes de chat. C'est la seule borne en amont du prefill : une boucle d'agent qui ne
# converge pas (relecture sans fin, délégation récursive) gonfle son contexte d'un tour à
# l'autre, et le prefill de ce contexte est ce qui sature le GPU et la mémoire wired Metal.
# Le modèle accepte 256k tokens et la route ne tronque pas l'entrée — sans ce plafond, rien
# n'arrête la croissance avant l'échec d'allocation. Compté en caractères et non en tokens
# pour ne dépendre ni du tokenizer ni du modèle chargé : ~4 caractères par token sur ce
# trafic, donc 240000 ≈ 60000 tokens.
MAX_INPUT_CHARS = int(os.getenv("MAX_INPUT_CHARS", "240000"))

# ── Origines autorisées à appeler l'API depuis un NAVIGATEUR ──────────────
# Vide par défaut, et ce défaut n'enlève rien : CORS ne s'applique qu'aux navigateurs.
# L'app iOS, OpenCode, curl et les scripts ne consultent jamais ces en-têtes, et Open WebUI
# joint l'API depuis son serveur, pas depuis la page.
#
# Une liste ouverte (« * ») a un effet que son écriture ne laisse pas voir : couplée aux
# identifiants, elle fait renvoyer à CHAQUE site l'autorisation de lire les réponses, donc
# de se servir du code utilisateur qu'une réponse contiendrait. N'ouvrir ici qu'une origine
# réellement servie dans un navigateur, jamais « * ».
CORS_ORIGINS = tuple(
    o.strip() for o in os.getenv("CORS_ORIGINS", "").split(",") if o.strip()
)

# Clé propre à /v1/raw, en plus des codes utilisateur. Cette route ne passe par aucun
# pipeline Jarvis et n'écrit rien en mémoire : elle sert les agents de code, qui ne sont
# pas quelqu'un. Leur donner un code utilisateur reviendrait à leur confier de quoi lire
# la mémoire et le courrier de cette personne sur toutes les autres routes.
# Vide = seuls les codes utilisateur sont acceptés.
RAW_API_KEY = os.getenv("RAW_API_KEY", "")

# ── Features ──────────────────────────────────────────────────────────────
SELF_MEMORY_PATH = os.getenv("SELF_MEMORY_PATH", "/app/data/jarvis-self.json")
EMBED_MODEL_NAME = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"

# ── Google Services (Gmail read+send, Calendar read) ──────────────────────
GOOGLE_CLIENT_ID = os.getenv("GOOGLE_CLIENT_ID", "")
GOOGLE_CLIENT_SECRET = os.getenv("GOOGLE_CLIENT_SECRET", "")
GOOGLE_CALENDAR_ID = os.getenv("GOOGLE_CALENDAR_ID", "primary")

# ── Morning Briefing ──────────────────────────────────────────────────────
BRIEFING_ENABLED = os.getenv("BRIEFING_ENABLED", "true").lower() == "true"
BRIEFING_TIME = os.getenv("BRIEFING_TIME", "07:30")  # HH:MM
BRIEFING_TIMEZONE = os.getenv("BRIEFING_TIMEZONE", "Europe/Paris")

# ── Proto-self reflection loop ─────────────────────────────────────────────
REFLECTION_INTERVAL_HOURS = int(os.getenv("REFLECTION_INTERVAL_HOURS", "6"))
CONV_ANALYSIS_INTERVAL_MINUTES = int(os.getenv("CONV_ANALYSIS_INTERVAL_MINUTES", "60"))

# Heure de la revue nocturne, dans le fuseau de BRIEFING_TIMEZONE. N'importe quelle heure
# relit une journée complète : la fenêtre est la veille LOCALE de chaque utilisateur, et la
# veille locale est entièrement passée quelle que soit l'heure du tir. Le choix est donc une
# affaire de charge — cinq appels LLM par utilisateur en priorité chat, donc un créneau sans
# trafic. AUTOCODE_HOUR se place après elle, et déplacer l'une sans l'autre les superpose.
NIGHTLY_REVIEW_HOUR = int(os.getenv("NIGHTLY_REVIEW_HOUR", "23"))

# Jours manqués rejoués au démarrage. APScheduler ne rejoue pas une échéance passée
# pendant l'arrêt : sans rattrapage, une nuit sans machine allumée est perdue, et la revue
# ne regarde que la veille. La borne existe parce que chaque jour rejoué coûte cinq appels
# LLM par utilisateur actif, en priorité chat, juste après un rallumage.
NIGHTLY_CATCHUP_MAX_DAYS = int(os.getenv("NIGHTLY_CATCHUP_MAX_DAYS", "3"))
MAX_CHAIN_ITERATIONS = int(
    os.getenv("MAX_CHAIN_ITERATIONS", "3")
)  # max actions per reflection cycle

# ── Boucle agentique (agent/) ─────────────────────────────────────────────
# Régime DISTINCT du proto-self : le proto-self observe et propose sans jamais agir sur le
# monde, l'agent agit — mais uniquement sur commande humaine explicite, jamais déclenché
# par le cycle de réflexion. Désactivé par défaut : AGENT_ENABLED=false ⇒ aucun worker
# démarré, aucune route montée, Jarvis est strictement celui d'avant.
AGENT_ENABLED = os.getenv("AGENT_ENABLED", "false").lower() in ("yes", "true", "1")

# Racine des espaces de travail. Une tâche = un sous-dossier {task_id}. C'est la SEULE
# zone où l'agent peut écrire (voir agent/sandbox.py).
AGENT_WORKSPACE = os.getenv("AGENT_WORKSPACE", "/opt/jarvis/agent_workspace")

# Budgets d'une tâche. max_steps borne la dérive, le timeout borne le temps réel.
AGENT_MAX_STEPS = int(os.getenv("AGENT_MAX_STEPS", "20"))
AGENT_TASK_TIMEOUT_MINUTES = int(os.getenv("AGENT_TASK_TIMEOUT_MINUTES", "45"))

# Tâches SIMULTANÉES par utilisateur, et non par jour : le worker n'en exécute qu'une à la
# fois, donc ce qu'il faut borner est la file qu'une personne peut constituer devant les
# autres, pas le nombre de commandes qu'elle passe dans la journée. Un plafond journalier
# refuserait une troisième demande légitime le soir alors que la machine est libre, et
# laisserait quand même empiler les trois d'un coup le matin.
#
# Le compte se vide de lui-même : une tâche terminée, échouée ou annulée n'est plus ouverte.
# 0 lève le plafond.
AGENT_MAX_OPEN_TASKS = int(os.getenv("AGENT_MAX_OPEN_TASKS", "3"))

# Plafond de tokens PAR PAS. Volontairement bas : le lock GPU background ne cède qu'ENTRE
# deux générations, donc ce plafond est le pire cas d'attente imposé à un tour de chat.
# Mesuré ~50 tok/s sur Qwen3.6-35B-A3B-5bit ⇒ 1200 tok ≈ 24 s. Ne pas monter sans mesurer.
# Les deux se partagent le MÊME budget : réflexion + sortie visible + appel d'outil.
# Relevés (1200/600) une fois le raisonnement du tour précédent réinjecté
# dans le contexte — à ce moment-là la réflexion sert vraiment à quelque chose, et 600
# tokens devenaient courts pour arbitrer entre huit outils sur un contexte de 17 k tokens.
# Le coût est une latence de chat : (AGENT_STEP_MAX_TOKENS ÷ 50 tok/s) secondes d'attente
# au pire pour un tour de conversation, soit ~44 s ici. La fenêtre de calme
# (AGENT_QUIET_SECONDS) rend le cas rare, elle ne le supprime pas.
# Le journal « think=N car » de chaque pas dit si la réflexion est coupée : si N frôle
# systématiquement AGENT_THINKING_BUDGET × 4, c'est qu'elle l'est.
AGENT_STEP_MAX_TOKENS = int(os.getenv("AGENT_STEP_MAX_TOKENS", "2200"))
AGENT_THINKING_BUDGET = int(os.getenv("AGENT_THINKING_BUDGET", "1000"))

# Plafond du pas d'ÉCRITURE. Un livrable transite par le paramètre `content` de write_file :
# il est donc généré à l'intérieur du bloc <tool_call>, et AGENT_STEP_MAX_TOKENS le coupe en
# plein milieu — le bloc n'est jamais fermé, aucun appel n'est détecté, le pas est perdu
# (mesuré : 6 pas consécutifs perdus sur une note de synthèse). Ce budget-là
# n'est dépensé qu'en cas de troncature avérée, et sans raisonnement : ~2 min de GPU au pire.
AGENT_WRITE_MAX_TOKENS = int(os.getenv("AGENT_WRITE_MAX_TOKENS", "6000"))

# Taille annoncée au modèle pour UN appel write_file. Une consigne « écris en plusieurs
# fois » sans chiffre est inapplicable : il ne peut pas connaître son propre plafond.
#
# Dérivé de AGENT_STEP_MAX_TOKENS et NON de AGENT_WRITE_MAX_TOKENS, à dessein : l'annoncer
# sur le budget de reprise ferait tronquer CHAQUE écriture, et la reprise à 6000 tokens
# (~2 min de GPU tenu) deviendrait le régime normal au lieu de l'exception — précisément ce
# que le plafond par pas protège. Marge 2:1 : 2 caractères par token là où le français en
# markdown en fait plutôt 3 à 4, le reste absorbe le bloc <tool_call> et le raisonnement.
#
# Écritures trop fragmentées à l'usage ? Monter AGENT_STEP_MAX_TOKENS — le coût se paie en
# latence de chat : (tokens ÷ 50) secondes d'attente au pire pour un tour de conversation.
AGENT_WRITE_MAX_CHARS = int(
    os.getenv(
        "AGENT_WRITE_MAX_CHARS",
        str(max(AGENT_STEP_MAX_TOKENS - AGENT_THINKING_BUDGET, 400) * 2),
    )
)

# Fenêtre de calme : on ne démarre un pas que si aucun chat n'a demandé le GPU depuis N s.
# Complète le lock, qui ne sait rien du tour de chat à venir. 0 = désactivée.
AGENT_QUIET_SECONDS = float(os.getenv("AGENT_QUIET_SECONDS", "45"))

# Troncature des sorties d'outil injectées dans le contexte (caractères).
# Relevé de 6000 à 15000, sur mesure. À 6000, une recherche web de 9984
# caractères perdait 40 % de sa matière — pendant qu'un contexte de tâche COMPLET pesait
# 7784 tokens, soit 24 % du plafond pratique du modèle (~32 k). On affamait l'agent article
# par article en laissant les trois quarts de la place vides.
# Le vrai garde-fou reste global : _CONTEXT_SOFT_CAP dans loop.py élide les plus vieux
# résultats quand la somme dépasse le budget, ce qui est le bon endroit pour arbitrer.
AGENT_MAX_TOOL_OUTPUT = int(os.getenv("AGENT_MAX_TOOL_OUTPUT", "15000"))

# Plafond d'UNE lecture de fichier (read_file). Plus haut que le plafond général : un
# fichier source doit tenir en UNE lecture. La pagination est ce que le modèle rate le
# plus mal — mesuré sur vitals.py (25 168 caractères, donc 2 lectures à
# 15 000) : l'indication « reprends avec offset=318 » a été ignorée quatre fois de suite,
# le modèle rejouant la même lecture jusqu'à épuiser la tâche. À 32 000, le fichier passe
# d'un coup et le problème ne se pose plus. Coût : ~8 000 tokens de contexte pour un gros
# fichier, sur les ~32 000 praticables — le contexte total d'une tâche mesurait 7 800.
AGENT_READ_MAX_CHARS = int(os.getenv("AGENT_READ_MAX_CHARS", "32000"))

# Plafond d'extraction d'UNE page lue par l'agent (fetch_url). Distinct de
# _PAGE_MAX_CHARS (6000), calibré pour le budget de contexte du chat : l'agent lit une
# source pour en tirer dates et chiffres exacts, et un article de presse dépasse
# largement 6000 caractères — c'est précisément la troncature qui l'a fait écrire des
# dates de 2024/2025 sur des faits de 2026.
AGENT_PAGE_MAX_CHARS = int(os.getenv("AGENT_PAGE_MAX_CHARS", "14000"))

# Plafonds d'un lien collé par l'utilisateur dans le chat : par page, puis pour l'ensemble
# des liens d'un message. Ils remplacent WEB_CHAR_BUDGET et le plafond par résultat de
# build_context, calibrés pour des extraits de recherche : un lien collé est le sujet du
# message, et le couper au tiers laisse le modèle commenter un article qu'il n'a pas lu.
USER_URL_MAX_CHARS = int(os.getenv("USER_URL_MAX_CHARS", "24000"))
USER_URL_CHAR_BUDGET = int(os.getenv("USER_URL_CHAR_BUDGET", "48000"))

# Score minimal pour qu'un extrait de la base documentaire soit rendu à l'agent.
# Le bruit coûte plus cher ici qu'au chat : un extrait faiblement pertinent y est au pire
# une phrase de trop dans un contexte que l'utilisateur relit, alors que l'agent ne peut
# PAS l'identifier comme tel et se met à diverger — mesuré : 5 appels, 19 435 caractères de
# règlement intérieur et de factures sur une tâche de renseignement.
# Le seuil est pourtant PLUS BAS que RAG_SCORE_THRESHOLD (0.55) et c'est délibéré : les
# deux scores ne portent pas sur la même chose. Le chat filtre une recherche sémantique
# large, l'agent interroge la base avec des requêtes par titre ou acronyme, que
# l'embedding multilingue encode mal. Le bruit y est borné par AGENT_MAX_TOOL_OUTPUT et par
# le budget de pas, pas par ce seuil.
# Abaissé de 0.60 à 0.35, après contre-exemple. 0.60 venait d'une
# calibration sur 5 requêtes DESCRIPTIVES ; il rejetait les requêtes par TITRE ou
# acronyme, que l'embedding multilingue encode mal : « VIT Conscienceness AI » → 0.53 et
# « Consciensness AI TACL » → 0.45 sur un corpus de 10 documents pourtant consacrés au
# sujet. Or l'étape 1 du RAG avait identifié le bon document PAR SON TITRE, sans seuil —
# et ce plancher défaisait ce travail.
#
# Il est de toute façon devenu redondant : depuis que RAG_SCORE_THRESHOLD est passé à
# 0.55, le bruit est bloqué à la source (« Zero Bytes » ne fait plus adopter aucun
# document). Ce plancher ne sert donc plus que de dernier filet, d'où sa valeur basse.
# Les scores restent affichés à l'agent : c'est à lui de juger de la pertinence.
AGENT_DOCS_MIN_SCORE = float(os.getenv("AGENT_DOCS_MIN_SCORE", "0.35"))

# Rétention des enregistrements de tâche dans Redis. Elle borne aussi la mémoire des
# séries récurrentes : une série dont la dernière exécution est sortie de l'index ne
# retrouve plus son antécédent — d'où une cadence qui doit rester largement en deçà.
AGENT_TASK_TTL = int(os.getenv("AGENT_TASK_TTL_DAYS", "30")) * 86400

# Relance des tâches récurrentes. Créneau nocturne : une série consomme le GPU par rafales
# de plusieurs minutes. Après le scan CVE (04:30) et assez tôt pour rendre la main avant le
# briefing du matin, seule tâche de la nuit attendue à une heure dite.
AGENT_RECURRENT_DAY = os.getenv("AGENT_RECURRENT_DAY", "mon")
AGENT_RECURRENT_HOUR = int(os.getenv("AGENT_RECURRENT_HOUR", "6"))

# Budgets propres aux séries, qui surchargent AGENT_MAX_STEPS et AGENT_TASK_TIMEOUT_MINUTES.
# Une tâche récurrente creuse un sujet plutôt que de répondre à une demande ponctuelle :
# elle ouvre ses sources une à une, et le budget ordinaire la force à conclure alors qu'il
# lui restait à lire. La contrainte haute n'est pas l'ambition mais le créneau —
# AGENT_RECURRENT_HOUR + la durée doit rester avant BRIEFING_TIME, seule tâche de la nuit
# attendue à une heure dite.
#
# Appliqués à CHAQUE tour, pas seulement à la création : une série relancée reprend la
# valeur courante, sinon régler ces clés n'aurait d'effet que sur les séries futures.
AGENT_RECURRENT_MAX_STEPS = int(os.getenv("AGENT_RECURRENT_MAX_STEPS", "30"))
AGENT_RECURRENT_TIMEOUT_MINUTES = int(os.getenv("AGENT_RECURRENT_TIMEOUT_MINUTES", "60"))

# Bornes du rappel passé au successeur. Le digest entre dans l'objectif, donc dans le
# contexte de chaque pas : plafonné pour qu'il reste une contrainte et ne devienne pas un
# texte à paraphraser.
AGENT_RECURRENT_MAX_TITRES = int(os.getenv("AGENT_RECURRENT_MAX_TITRES", "20"))
AGENT_RECURRENT_MAX_DOMAINES = int(os.getenv("AGENT_RECURRENT_MAX_DOMAINES", "40"))

# Envoi du livrable par courriel au demandeur, à la fin de la tâche. Le push iOS annonce,
# le courriel transporte : plafonné à 500 caractères et lu sur un écran verrouillé, une
# notification ne peut pas porter un rapport. Destinataire = le demandeur lui-même, depuis
# son propre compte Google ; jamais un tiers.
AGENT_EMAIL_REPORT = os.getenv("AGENT_EMAIL_REPORT", "true").lower() in ("yes", "true", "1")

# Plafond du corps du courriel. Au-delà, le document est tronqué avec un renvoi vers le
# workspace — un rapport de plusieurs centaines de kilooctets ne se lit pas dans un client
# de messagerie, et certains les rejettent.
AGENT_EMAIL_MAX_CHARS = int(os.getenv("AGENT_EMAIL_MAX_CHARS", "120000"))

# ── Shell agentique (Phase 2) ─────────────────────────────────────────────
# Désactivé par défaut. Un shell sous le compte de l'utilisateur est la capacité la plus
# dangereuse de la boucle : elle s'active sciemment, jamais par héritage de configuration.
# Confinement : seatbelt (écriture workspace+/tmp, pas de réseau, secrets illisibles),
# liste noire, quota et délai. Voir agent/shell.py.
AGENT_SHELL_ENABLED = os.getenv("AGENT_SHELL_ENABLED", "false").lower() in ("yes", "true", "1")

# Délai par commande. Court volontairement : une commande qui dépasse est presque toujours
# une commande interactive ou en boucle, pas un traitement long légitime.
AGENT_SHELL_TIMEOUT = float(os.getenv("AGENT_SHELL_TIMEOUT", "60"))

# Quota de commandes par tâche — borne les dégâts d'une boucle que les autres détecteurs
# laisseraient passer (arguments variables à chaque appel).
AGENT_SHELL_MAX_CALLS = int(os.getenv("AGENT_SHELL_MAX_CALLS", "25"))

# Réseau dans le shell. Coupé par défaut : l'agent a déjà web_search et fetch_url, qui
# passent par du code journalisé et borné. Un `curl` libre est le chemin d'exfiltration le
# plus court qui soit. Ne l'ouvrir que pour une tâche qui l'exige vraiment (pip, git clone).
AGENT_SHELL_NETWORK = os.getenv("AGENT_SHELL_NETWORK", "false").lower() in ("yes", "true", "1")

# Racines lisibles en plus du workspace (lecture seule, jamais d'écriture). Sert la
# lecture du code source prévue en Phase 1 d'Autocoding (ROADMAP).
AGENT_READONLY_ROOTS = tuple(
    p.strip()
    for p in os.getenv(
        "AGENT_READONLY_ROOTS",
        "/opt/jarvis/jarvis-core/src,/opt/jarvis/scripts,/opt/jarvis/DOCS",
    ).split(",")
    if p.strip()
)

# ── Autocoding nocturne (autocode/) ───────────────────────────────────────
# Troisième régime autonome, à ne confondre ni avec le proto-self (qui propose) ni avec la
# boucle agentique sur commande humaine (qui agit à la demande) : celui-ci se déclenche
# seul, chaque nuit, et produit un PATCH — jamais appliqué, déposé avec sa preuve.
# Interrupteur distinct d'AGENT_ENABLED : deux capacités, deux décisions.
AUTOCODE_ENABLED = os.getenv("AUTOCODE_ENABLED", "false").lower() in ("yes", "true", "1")

# Racine du dépôt, d'où partent le worktree et le patch.
JARVIS_ROOT = os.getenv("JARVIS_ROOT", str(pathlib.Path(__file__).resolve().parents[2]))

# Identifiants OAuth du projet Google, déposés à la main pour la génération de jetons.
# La constante n'existe pas pour lire ce fichier — aucun code de Jarvis ne le lit — mais
# pour que l'agent puisse le REFUSER : il est sous `scripts/`, qui est une racine de
# lecture, donc sans elle `read_file` le rend en clair. Déclaré ici, à un seul endroit,
# pour que le bac à sable et le profil seatbelt ne puissent pas désigner deux chemins.
GOOGLE_CLIENT_SECRET_FILE = os.getenv(
    "GOOGLE_CLIENT_SECRET_FILE",
    os.path.join(JARVIS_ROOT, "scripts", "client_secret.json"),
)

# Étagère des livrables : un sous-dossier par run, stable et consultable. Distinct du
# workspace de la tâche, qui est un brouillon et dont le worktree est détruit à la fin.
AUTOCODE_DIR = os.getenv("AUTOCODE_DIR", os.path.join(JARVIS_ROOT, "autocode"))

# Le vivier de cibles, écrit et maintenu à la main. Le modèle choisit DEDANS, il n'invente
# jamais d'objectif : un champ texte libre piloté par un modèle dérive, et une tâche
# agentique coûte cent fois plus cher qu'une proposition de prompt.
AUTOCODE_POOL_FILE = os.getenv(
    "AUTOCODE_POOL_FILE", os.path.join(JARVIS_ROOT, "DOCS", "AUTOCODE.md")
)

# Heure du cycle. Après la revue nocturne (NIGHTLY_REVIEW_HOUR) et avant le scan CVE
# (04:30), hors de la fenêtre où la revue fait cinq appels LLM par utilisateur en priorité
# chat — compter environ deux heures après elle.
AUTOCODE_HOUR = int(os.getenv("AUTOCODE_HOUR", "2"))

# Budgets propres à une tâche de code : écrire du code demande plus de pas que rédiger une
# note, et à 2 h du matin rien ne dispute le GPU. Surchargent AGENT_MAX_STEPS et
# AGENT_TASK_TIMEOUT_MINUTES pour la seule origine `autocode`.
AUTOCODE_MAX_STEPS = int(os.getenv("AUTOCODE_MAX_STEPS", "40"))
AUTOCODE_TIMEOUT_MINUTES = int(os.getenv("AUTOCODE_TIMEOUT_MINUTES", "90"))

# Réflexion par pas, pour la seule origine `autocode`. Un pas d'autocoding tranche un
# diagnostic sur du code : à AGENT_THINKING_BUDGET, la réflexion est coupée de force
# précisément sur les pas où l'agent décide ce qu'est le défaut. L'argument de latence qui
# borne AGENT_THINKING_BUDGET ne vaut pas ici, rien ne dispute le GPU à 2 h du matin.
# Le plafond du pas inclut la réflexion : il garde la même marge de sortie que
# AGENT_STEP_MAX_TOKENS, sinon l'appel d'outil serait tronqué derrière une réflexion pleine.
AUTOCODE_THINKING_BUDGET = int(os.getenv("AUTOCODE_THINKING_BUDGET", "3000"))
AUTOCODE_STEP_MAX_TOKENS = int(os.getenv("AUTOCODE_STEP_MAX_TOKENS", "4200"))

# Au-delà, le patch est rejeté mécaniquement. La consigne est « correctif chirurgical » :
# un diff qui déborde n'est pas un gros correctif, c'est un correctif qui a dérivé.
AUTOCODE_MAX_DIFF_LINES = int(os.getenv("AUTOCODE_MAX_DIFF_LINES", "200"))

# Sommeil d'une cible tranchée par l'humain. Même doctrine que refine_prompt : le
# mécanisme est borné en DÉBIT, l'approbation humaine est le filtre de pertinence.
AUTOCODE_COOLDOWN_DAYS = int(os.getenv("AUTOCODE_COOLDOWN_DAYS", "30"))

# Conservation des dossiers de livraison `autocode/`. Ne touche pas Redis : le journal et
# les cooldowns sont la mémoire de la sélection, déjà bornés, et les vider avec le dossier
# ferait reproposer le lendemain un sujet tranché.
AUTOCODE_RETENTION_DAYS = int(os.getenv("AUTOCODE_RETENTION_DAYS", "30"))

# Lecture de contrôle : le vivier ne se remplit que de tracebacks et d'ajouts à la main,
# donc un module qui ne tombe jamais n'est jamais relu. Le parcours ajoute le module le
# moins récemment examiné, au rang le plus bas — un symptôme réel passe toujours devant.
AUTOCODE_PARCOURS = os.getenv("AUTOCODE_PARCOURS", "true").lower() == "true"

# Délai avant qu'un module relu redevienne candidat. Trop court, le parcours repasse sur
# ce qu'il vient de lire au lieu d'avancer ; il tient le rythme d'un module par nuit.
AUTOCODE_PARCOURS_JOURS = int(os.getenv("AUTOCODE_PARCOURS_JOURS", "60"))

# Plafond de lignes d'un fichier cible. Il gardait contre la pagination d'un module qui ne
# tient pas dans AGENT_READ_MAX_CHARS ; `read_file` rend désormais une CARTE de ce module —
# ses imports, puis chaque définition avec son numéro de ligne — au lieu de le tronquer, et
# c'est elle qui répond au problème : l'agent rouvre à l'offset qu'il vise. Le plafond est
# donc porté au-dessus du plus gros module du dépôt, pour n'en écarter aucun du vivier.
AUTOCODE_MAX_TARGET_LINES = int(os.getenv("AUTOCODE_MAX_TARGET_LINES", "2500"))

# Fichiers qu'un patch ne peut pas toucher, même avec approbation. Le tronc commun
# (config, prompts) casse tout le monde à la fois ; les fichiers d'état sont des données,
# pas du code, et un patch qui les réécrit détruit de la mémoire.
AUTOCODE_PROTECTED = tuple(
    p.strip()
    for p in os.getenv(
        "AUTOCODE_PROTECTED",
        "jarvis-core/src/config.py,jarvis-core/src/prompts_fr.py,"
        "jarvis-core/src/prompts_en.py,jarvis-core/src/prompts.py,"
        ".env,users_list.json,jarvis-self.json",
    ).split(",")
    if p.strip()
)

# ── Autocoding — prompt self-modification ─────────────────────────────────
# Number of times a knowledge gap must be flagged before a prompt-refine is triggered
# REFINE_PROMPT_THRESHOLD supprimé. Il exprimait « ne proposer une
# amélioration de prompt que si la lacune revient au moins 3 fois », mais aucun code ne le
# lisait — et le compteur qu'il aurait dû lire ne pouvait pas mesurer une récurrence : le
# slug de sujet est tronqué à 40 caractères, sans rapprochement sémantique, donc deux
# formulations du même problème comptaient séparément. refine_prompt est désormais borné en
# DÉBIT (une proposition en vol, 30 j de sommeil par sujet tranché) plutôt qu'en récurrence,
# parce que l'approbation humaine est déjà le filtre de pertinence : le garde n'a qu'à
# éviter de noyer la personne qui relit.
# Stores prompt_proposals.json + prompt_overrides.json (inside the /app/data volume)
PROMPT_DATA_DIR = os.path.join(os.path.dirname(SELF_MEMORY_PATH), "prompts")

# ── Langue de l'instance ──────────────────────────────────────────────────
# Choisit le jeu de prompts chargé par `prompts.py` (`prompts_fr` / `prompts_en`).
#
# UNE LANGUE PAR INSTANCE, pas par utilisateur. Le choix est fait au démarrage et ne change
# plus : c'est ce qui permet aux 48 sites d'appel de `get_prompt()` de rester ignorants de
# la langue, et ce qui met l'autocoding à l'abri du mélange — une surcharge approuvée ne
# peut pas être servie dans une langue où l'échec n'a jamais été observé.
#
# `prompts.py` relit cette variable directement dans l'environnement plutôt que de
# l'importer d'ici : `config` importe `helpers`, qui importe `llm/local`, qui importe
# `prompts`. La déclarer ici sert la documentation et `/status`, pas la résolution.
JARVIS_LANG = os.getenv("JARVIS_LANG", "fr").strip().lower()

# ── Router training data collector ────────────────────────────────────────
# JSONL file of (message, routing_json) pairs for future LoRA fine-tuning.
# Mount on host: ./RouterData:/app/router_data  (see docker-compose.yml)
ROUTER_DATA_DIR = os.getenv("ROUTER_DATA_DIR", "/app/router_data")

# Corpus LOCAL d'exemples de routage, ajouté aux phrases-types du tier 0 (embed_router).
# Vide par défaut, et c'est délibéré : ce fichier contient les messages réels du foyer, il
# ne peut pas être livré avec Jarvis. Chaque déploiement construit le sien —
# `_log_routing_sample` alimente routing_samples.jsonl à chaque décision de routage — puis
# l'active ici quand il est jugé assez propre. Tant qu'il est vide, le routeur fonctionne
# sur les seules phrases-types livrées.
EMBED_ROUTER_CORPUS = os.getenv("EMBED_ROUTER_CORPUS", "").strip()

# ── Conversation storage limits ───────────────────────────────────────────
CHAT_MAX_MESSAGES = int(
    os.getenv("CHAT_MAX_MESSAGES", "100")
)  # server-side Redis LTRIM cap
IOS_MAX_MESSAGES = int(
    os.getenv("IOS_MAX_MESSAGES", "50")
)  # messages returned to iOS app
CHAT_LOG_TTL = (
    int(os.getenv("CHAT_LOG_TTL_DAYS", "90")) * 86400
)  # raw log expiry (seconds)

# ── Memory thresholds ─────────────────────────────────────────────────────
IMPORTANCE_THRESHOLD = 0.35

# Similarité minimale pour qu'un souvenir soit seulement CANDIDAT au rappel (search_memory).
# Passé de 0.7 à 0.45. 0.7 datait du 21/03 et n'avait jamais été mesuré : il
# rendait la recherche vectorielle quasi inerte.
#
# Calibré sur 183 paires étiquetées tirées du convlog réel — le message d'un échange face au
# résumé produit par CE MÊME échange (positif), et face aux résumés de tous les autres
# (négatif, n=33306) :
#
#     positifs   médiane 0.532   p10 0.247   p90 0.749
#     négatifs   médiane 0.109   p10 -0.018  p90 0.271
#
#     seuil   rappel   bruit
#      0.70    18.6 %   0.02 %      <- ancien réglage
#      0.55    47.5 %   0.26 %
#      0.45    62.8 %   1.00 %      <- retenu
#      0.40    67.8 %   2.07 %
#
# Les deux distributions sont largement séparées ; le coût du rappel supplémentaire est
# donc faible. En dessous de 0.45 on paie 1 point de bruit pour 2 à 3 points de rappel, et
# le gain s'aplatit. Ordre de grandeur cohérent avec OPINIONS_EMBED_THRESHOLD (0.40),
# calibré le même jour sur le même modèle d'embedding ; on reste un cran plus strict ici
# parce qu'un souvenir est injecté comme un FAIT sur l'utilisateur, là où une opinion ne
# porte qu'un ton.
#
# Ce seuil ne gouverne que l'ADMISSION. Le classement (similarité 0.50 + importance 0.30 +
# récence 0.20, puis top-N) reste inchangé et écarte les candidats faibles.
RECALL_MEMORY_SIMILARITY_THRESHOLD = float(
    os.getenv("RECALL_MEMORY_SIMILARITY_THRESHOLD", "0.45")
)
NOVELTY_THRESHOLD = 0.25

# ── Souvenirs propres à Jarvis (journal intime) ───────────────────────────
# Ses souvenirs vivent dans la même collection que ceux des utilisateurs, sous ce code.
# `_build_memory_filter` ne filtre que sur `user_code` : le stockage, le rappel, le
# classement et la déduplication s'appliquent sans modification.
SELF_MEMORY_CODE = "JARVIS"

# Plancher d'écriture. Un journal qui consigne chaque échange est un log, pas une mémoire :
# les entrées de faible importance ne remontent jamais au rappel (classement par
# similarité 0.50 + importance 0.30 + récence 0.20) et n'auront servi qu'à faire grossir la
# collection. Strict par construction — seul ce qui est marquant s'écrit.
SELF_MEMORY_MIN_IMPORTANCE = float(os.getenv("SELF_MEMORY_MIN_IMPORTANCE", "0.65"))

# Le rappel du journal mêle deux sources, pour la même raison que <introspection_jarvis>
# est injecté sans tri : un souvenir est écrit en méta (« j'ai ressenti », « j'ai compris »)
# quand le message est concret, et la similarité ne les rapproche pas de façon fiable.
#   • un SOCLE permanent — les plus marquants, portés en permanence, comme un humain porte
#     ce qui l'a marqué sans avoir à le chercher ;
#   • un rappel par SIMILARITÉ — ce que la conversation en cours fait remonter.
SELF_MEMORY_PERMANENT_N = int(os.getenv("SELF_MEMORY_PERMANENT_N", "3"))
SELF_MEMORY_SIMILAR_N = int(os.getenv("SELF_MEMORY_SIMILAR_N", "2"))

# Seuil d'admission propre au journal, distinct de RECALL_MEMORY_SIMILARITY_THRESHOLD.
# Une entrée de journal est une phrase à la première personne, plus longue et plus abstraite
# qu'un fait sur l'utilisateur : le modèle d'embedding dilue la similarité avec la longueur,
# et elle partage moins de vocabulaire avec la question. Les scores sont donc décalés vers le
# bas. Mesuré sur trois souvenirs et dix-neuf requêtes :
#
#   pertinent   0.062 – 0.642     selon la formulation du souvenir
#   hors-sujet  -0.069 – 0.288
#
# Les bandes se chevauchent : sur trois souvenirs mesurés, deux se rappellent proprement,
# le troisième pas du tout. Aucun seuil ne rend ce rappel fiable — c'est le SOCLE permanent
# qui garantit la présence, la similarité n'apporte que de la variabilité. D'où un seuil
# haut : mieux vaut ne rien ajouter que d'ajouter du hors-sujet.
SELF_MEMORY_RECALL_THRESHOLD = float(os.getenv("SELF_MEMORY_RECALL_THRESHOLD", "0.40"))

# Fenêtre de récence pour le scoring des souvenirs autobiographiques dans search_memory().
# Les souvenirs épisodiques utilisent une fenêtre de 30 jours (hardcodée).
# Les autobiographiques (milestones durables) méritent une fenêtre plus longue pour rester
# pertinents dans le score de rappel même après plusieurs mois.
AUTOBIO_RECENCY_WINDOW_DAYS = int(os.getenv("AUTOBIO_RECENCY_WINDOW_DAYS", "365"))

# Fenêtre de rétention épisodique : les souvenirs épisodiques plus récents que cette valeur
# sont EXEMPTÉS de la consolidation mensuelle — ils restent accessibles en recall pendant
# cette période avant d'être compressés en autobio.
# 45 jours = fenêtre confortable (6 semaines de contexte moyen terme).
# Min raisonnable : 30j. Max : 60j.
EPISODIC_RETENTION_DAYS = int(os.getenv("EPISODIC_RETENTION_DAYS", "45"))

# Seuil de similarité cosine au-dessus duquel un nouvel événement autobiographique est
# considéré comme un doublon et ignoré (pas de stockage Qdrant).
# 0.85 = très similaire en sens mais formulation différente tolérée.
# Augmenter vers 0.95 pour être plus permissif (moins de dédup).
AUTOBIO_DEDUP_THRESHOLD = float(os.getenv("AUTOBIO_DEDUP_THRESHOLD", "0.82"))

# Décroissance mémorielle mensuelle des souvenirs autobiographiques.
# DECAY_FACTOR        : multiplicateur appliqué à importance à chaque passe (0.85 = -15 %/mois).
# DECAY_THRESHOLD     : en dessous, le souvenir est supprimé de Qdrant.
# DECAY_DURABLE_MIN   : importance initiale >= cette valeur → exempt de décroissance.
# CONSOLIDATION_IMPORTANCE : score assigné aux milestones issus de la consolidation mensuelle.
#
# DECAY_DURABLE_MIN est passé de 1.0 à 0.85, parce qu'à 1.0 l'exemption était
# INATTEIGNABLE pour tout ce que Jarvis apprend des conversations :
#   • la revue nocturne borne l'importance de ses faits durables à [0.5, 0.9]
#     (self/nightly.py) — donc jamais 1.0, donc jamais exempt ;
#   • le renforcement au rappel plafonne à DURABLE_MIN - 0.05 (memory/vectors.py),
#     délibérément SOUS la ligne — donc aucun rappel, si fréquent soit-il, ne pouvait
#     rendre un souvenir permanent ;
#   • seule la consolidation mensuelle écrivait à 1.0, exactement sur la ligne.
# Le seul souvenir immortel était donc le résumé de lot produit par la machine, et les
# faits que le modèle avait jugés durables mouraient tous. Mesuré sur les 156 points de la
# collection : 24 immortels (les lots compressés), 132 mortels, dont 80 déjà sous 0,31.
#
# À 0.85 : un fait que la revue nocturne a jugé « significatif » (0.85–0.9) devient
# permanent, ce qui est exactement ce que la docstring promettait. En dessous, il décroît.
# Le plafond de renforcement devient 0.80 : le rappel renforce, il n'affranchit pas.
MEMORY_DECAY_FACTOR = float(os.getenv("MEMORY_DECAY_FACTOR", "0.85"))
MEMORY_DECAY_THRESHOLD = float(os.getenv("MEMORY_DECAY_THRESHOLD", "0.15"))
MEMORY_DECAY_DURABLE_MIN = float(os.getenv("MEMORY_DECAY_DURABLE_MIN", "0.85"))
MEMORY_CONSOLIDATION_IMPORTANCE = float(
    os.getenv("MEMORY_CONSOLIDATION_IMPORTANCE", "1.0")
)

# Durée de rétention des projets "done" dans la liste Redis active (en jours).
# Passé ce délai, un projet terminé est retiré automatiquement au prochain update.
# Les projets importants sont de toute façon consolidés vers Qdrant (mémoire autobiographique)
# lors du nightly review, donc l'information n'est pas perdue.
DONE_PROJECT_TTL_DAYS = int(os.getenv("DONE_PROJECT_TTL_DAYS", "180"))

# Au-delà de ce délai sans mise à jour, un projet in_progress est clos automatiquement :
# l'analyzer ne referme jamais un projet qu'on cesse simplement d'évoquer, et la relance
# vers l'utilisateur (flag_project_stall) ne passe pas quand aucun canal n'est disponible.
# Sans ce plafond, un in_progress oublié encombre le contexte indéfiniment.
STALE_PROJECT_DAYS = int(os.getenv("STALE_PROJECT_DAYS", "60"))

# Une tâche datée sans nouvelle depuis son échéance est close après ce délai. Elle a eu sa
# relance le jour J (flag_project_stall) : un silence qui suit dit qu'elle est faite ou
# abandonnée, et une échéance dépassée reste sinon signalée « en retard » à chaque tour
# jusqu'aux STALE_PROJECT_DAYS.
OVERDUE_TASK_CLOSE_DAYS = int(os.getenv("OVERDUE_TASK_CLOSE_DAYS", "14"))

# Nombre maximum d'entrées conservées dans le journal de croissance (growth_log) de jarvis-self.json.
# Chaque entrée représente un résumé quotidien par utilisateur (1 entrée/utilisateur/jour).
# Avec 2 utilisateurs actifs, 60 = environ un mois de journal avant rotation.
GROWTH_LOG_MAX_ENTRIES = int(os.getenv("GROWTH_LOG_MAX_ENTRIES", "60"))

# Fenêtre du journal injectée dans le calcul d'introspection nocturne. Celui-ci ne voit
# sinon que la journée écoulée, alors qu'il forme des dispositions — lesquelles ne se
# reconnaissent qu'à leur récurrence. Deux semaines suffisent à faire apparaître une
# répétition ; tout le journal coûterait ~4900 tokens sur un appel raisonnant.
GROWTH_LOG_INTROSPECTION_JOURS = int(os.getenv("GROWTH_LOG_INTROSPECTION_JOURS", "14"))

# ── Plafonds des autres listes de jarvis-self.json ────────────────────────
# Ces trois listes étaient tronquées par des tranches EN DUR, réparties dans quatre
# fichiers (self/state.py, memory/selfmem.py, self/nightly.py, self/actions.py). Elles
# vieillissent par le haut sans un mot dès qu'elles saturent : la mémoire longue de Jarvis
# sur lui-même partait donc silencieusement, et rien ne permettait de le savoir ni de
# l'ajuster sans toucher au code.
#
# Relevé : opinions était À 50/50, donc en troncature permanente depuis un
# moment — chaque nouvelle opinion en effaçait une ancienne.
#
# Défauts = valeurs d'origine : aucun changement de comportement tant qu'on ne les règle
# pas. C'est la sonde scripts/memory_report.py qui surveille leur remplissage.
OPINIONS_MAX_ENTRIES = int(os.getenv("OPINIONS_MAX_ENTRIES", "120"))

# ── Réinjection des opinions (<avis_jarvis>, pipeline.py) ─────────────────────
# Sélection par proximité sémantique entre le message et `topic + opinion`. Mesuré le
# sur 261 messages réels du convlog :
#
#   lexical (keyword_overlap_score)  20 % des tours — et 80 % de repli sur la plus récente
#   embedding, seuil 0,45            13 %
#   embedding, seuil 0,40            28 %   ← retenu
#   embedding, seuil 0,35            41 %   (précision qui se dégrade)
#
# L'embedding réussit ici là où il a échoué pour les apprentissages : une opinion porte sur
# un SUJET, dans le même registre que le message (« les gains de latence sont de 0,5 s » →
# `quantification_locale`, sans un mot en commun). Un apprentissage est écrit en méta sur la
# conduite — c'est cet écart de registre qui condamnait l'autre, pas la méthode.
#
# Aucune correspondance → AUCUNE opinion. L'ancien repli sur `opinions[-1:]` a été mesuré
# inerte (eval_opinions.py) : il ne contaminait pas la réponse, mais ne donnait pas non plus
# la « voix » qu'il promettait — ~70 tokens sur 80 % des tours pour rien.
OPINIONS_EMBED_THRESHOLD = float(os.getenv("OPINIONS_EMBED_THRESHOLD", "0.40"))
OPINIONS_MAX_INJECTED = int(os.getenv("OPINIONS_MAX_INJECTED", "3"))
# SELF_NOTES_MAX_ENTRIES retirée avec la liste `self_notes` : son bloc
# d'injection en conversation lisait la mauvaise clé depuis avril et n'avait jamais rien
# affiché, et la connaissance de soi tient désormais dans INTROSPECTION_AXES.

# Trace historique des révisions d'axes — sert à relire comment un axe a bougé, jamais
# injectée en conversation. Les axes eux-mêmes sont bornés par construction (9), il n'y a
# donc plus de plafond à régler sur la connaissance de soi elle-même.
INTROSPECTION_LOG_MAX_ENTRIES = int(os.getenv("INTROSPECTION_LOG_MAX_ENTRIES", "200"))

# ── Introspection de Jarvis : 9 axes fixes ────────────────────────────────────────
# Remplace la liste `learnings`, qui accumulait sans fin des aperçus indexés par SUJET.
# Deux constats (RESEARCH/RESULTATS.md) ont conduit à ce changement :
#
#   1. Sur 17 apprentissages produits indépendamment, le modèle redécouvrait les mêmes
#      huit axes nuit après nuit. La liste ne grandissait pas en contenu, seulement en
#      longueur — 17 quasi-doublons en route vers le plafond de 100.
#   2. Aucun mécanisme de rappel par pertinence n'a tenu (quatre essayés). La cause est
#      structurelle : un apprentissage est écrit en méta, un message est concret. Et sur
#      une relance (« et pour ma mère ? »), le message ne porte plus aucun sujet.
#
# Une disposition ne se rappelle pas, elle est toujours là : les axes non vides sont donc
# injectés en PERMANENCE, et le coût est borné par construction (9 lignes) au lieu de
# croître avec l'usage.
#
# Les axes ne sont pas dérivés de ce que le modèle a produit — ils viennent de cadres
# publiés, ce qui évite la circularité. Le consensus Delphi de Nature Reviews Psychology
# (2026) retient que la connaissance de soi est « largement spécifique à un domaine »,
# d'où des axes séparés plutôt qu'une liste indifférenciée.
#
#   controle, communion               circumplexe interpersonnel (Wiggins 1979) — les deux
#                                     axes orthogonaux de la conduite interpersonnelle.
#                                     « controle » traduit *agency* (dominance ↔ soumission).
#   meta_personne/tache/strategie     métacognition (Flavell 1979) — la seule taxonomie
#                                     conçue pour ce qu'un système sait de sa propre
#                                     cognition.
#   affect_antecedent/reponse         modèle processuel de la régulation émotionnelle
#                                     (Gross) — avant que l'état s'installe / après.
#   autonomie_autre, competence_autre théorie de l'autodétermination (Deci & Ryan 1985) —
#                                     les besoins de l'INTERLOCUTEUR, pas de Jarvis. Son
#                                     troisième besoin, la relation, est replié dans
#                                     `communion` : les deux se recouvraient trop.
#
# Ces cadres décrivent des humains ; les appliquer ici est une analogie, pas un fait
# acquis. Le dispositif la rend testable : un axe qui reste vide ou ne produit que des
# platitudes est un axe qui ne mord pas sur ce qu'est Jarvis.
INTROSPECTION_AXES: dict[str, str] = {
    "controle": "quand je prends la main, quand je la laisse",
    "communion": "quand je me rapproche, quand je garde la distance, comment j'entretiens le lien",
    "meta_personne": "ce que je sais de mes propres capacités et de mes limites",
    "meta_tache": "ce que ce type de demande exige vraiment",
    "meta_strategie": "quelle approche porte, et dans quelles conditions",
    "affect_antecedent": "ce qui déclenche mes états, et comment je les réévalue",
    "affect_reponse": "comment je module ce qui sort une fois l'état installé",
    "autonomie_autre": "soutenir son choix plutôt que le diriger",
    "competence_autre": "reconnaître et renforcer sa maîtrise",
}


# ══════════════════════════════════════════════════
#  USER MANAGEMENT — loaded from users_list.json
# ══════════════════════════════════════════════════

USERS_LIST_PATH = os.getenv("USERS_LIST", "/app/data/users_list.json")

# Full user objects keyed by access code
USERS: dict[str, dict] = {}

try:
    with open(USERS_LIST_PATH, encoding="utf-8") as _f:
        _raw: list[dict] = json.load(_f)
    for _u in _raw:
        code = _u.get("code", "").strip()
        if code:
            USERS[code] = _u
    logger.info("Loaded %d users from %s", len(USERS), USERS_LIST_PATH)
except OSError as _e:
    # OSError et non FileNotFoundError : le bac à sable de l'agent refuse ce fichier, et un
    # refus lève PermissionError. Ne rattraper que l'absence ferait échouer l'import de
    # config à l'intérieur du bac — donc toute la suite de tests que `verify` y lance,
    # au motif d'une garde qui fonctionne.
    logger.error("users_list.json unreadable at %s (%s) — no users loaded",
                 USERS_LIST_PATH, type(_e).__name__)
except json.JSONDecodeError as _e:
    logger.error("users_list.json is invalid JSON: %s", _e)

# ── Derived dicts (backward-compatible with existing code) ────────────────
# code → firstname
USER_CODES: dict[str, str] = {code: u["firstname"] for code, u in USERS.items()}

# codes with admin: true — allowed to approve/reject prompt proposals
USER_ADMINS: set[str] = {code for code, u in USERS.items() if u.get("admin") is True}

# codes with enfant: true — receive CHILD_GUIDANCE in their system prompt
USER_CHILDREN: set[str] = {code for code, u in USERS.items() if u.get("enfant") is True}

# code → email (empty string = no email delivery)
USER_EMAILS: dict[str, str] = {code: u.get("mail", "") for code, u in USERS.items()}

# email → code (reverse index — used by the OpenWebUI proxy to identify users by email)
EMAIL_TO_CODE: dict[str, str] = {
    u.get("mail", "").lower(): code for code, u in USERS.items() if u.get("mail")
}

# code → city for weather
USER_CITIES: dict[str, str] = {
    code: u.get("city", "Paris") for code, u in USERS.items()
}

# code → timezone name (IANA)
USER_TIMEZONES: dict[str, str] = {
    code: u.get("timezone", "Europe/Paris") for code, u in USERS.items()
}

# codes with trading enabled
USER_TRADING: list[str] = [code for code, u in USERS.items() if u.get("trading", False)]

# codes with a connected Google account (Gmail + Calendar access)
# Only these users receive calendar/Gmail data in briefings and chat.
USER_GOOGLE: set[str] = {code for code, u in USERS.items() if u.get("google", False)}

# Per-user Google OAuth refresh tokens.
# Loaded from GOOGLE_REFRESH_TOKEN_<CODE> env vars for each user with "google": true.
# No fallback — each user must have their own token (prevents cross-account calendar leaks).
# To enable a user: set "google": true in users_list.json AND add their token to .env.
GOOGLE_USER_TOKENS: dict[str, str] = {}
for _code in USER_GOOGLE:
    _tok = os.getenv(f"GOOGLE_REFRESH_TOKEN_{_code}", "")
    if _tok:
        GOOGLE_USER_TOKENS[_code] = _tok

# ── APNs (Apple Push Notification service) ───────────────────────────────────
# Key and identifiers from developer.apple.com → Certificates, IDs & Profiles → Keys
APNS_KEY_ID   = os.getenv("APNS_KEY_ID",   "")   # 10-char alphanumeric key ID
APNS_TEAM_ID  = os.getenv("APNS_TEAM_ID",  "")   # 10-char team ID
APNS_BUNDLE_ID = os.getenv("APNS_BUNDLE_ID", "com.example.JarvisApp")
APNS_KEY_PATH = os.getenv("APNS_KEY_PATH", "")   # absolute path to AuthKey_XXXXXX.p8
APNS_ENV      = os.getenv("APNS_ENV",      "production")  # "production" or "sandbox"
