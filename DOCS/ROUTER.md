# The Tier-1 router — a fine-tuned model, not a prompt

The intent router that settles what each request costs is **a LoRA fine-tune of
Qwen2.5-1.5B-Instruct**, served merged and quantised as
`models/hub/Qwen2.5-1.5B-router-v3-6bit`.

That one sentence has a consequence the rest of this file exists for: **its prompt is part
of the trained artefact.** `ROUTER_SYSTEM` and `ROUTER_USER` are not instructions the model
reads at inference — they are the fixed prefix it was conditioned on. Editing either one
without retraining degrades the router instead of improving it.

> **Training artefacts are not in Git.** `RouterData/` is gitignored — datasets, adapters
> and the frozen per-version prompts live only on the machine. A clone has the serving code
> and this file, not the means to reproduce the model.

---

## It is French-only

The training prompt is French: `router_system_v4.txt` (and v3's before it, imported from
`prompts_fr`) is written into every line of `train.jsonl`. There has never been an English
training run.

So on `JARVIS_LANG=en` the router is served `prompts_en.ROUTER_SYSTEM` — a prompt this LoRA
has never seen. The router is, in practice, francophone: an English instance runs it out of
distribution on every request. Nothing in the code reports this, because nothing can see it.

Two ways out, neither taken: keep serving the French router prompt whatever the UI language
(the router's output is JSON, not prose, so its prompt need not be localised), or build a
second dataset and a second adapter. If you ever switch an instance to English, decide this
first.

## Why the prompt cannot be edited in isolation

`lora_config_v3.yaml` sets `mask_prompt: true`. The system prompt is ~1155 tokens, identical
on all 730 training lines, and masked out of the loss — the model never learns to reproduce
it, only to emit the ~10 output tokens *given* it. The prefix is therefore closer to a
calibration constant than to an instruction.

The cost of drift is measured, twice, on this very model:

| Change | Effect |
|---|---|
| One example added to `ROUTER_SYSTEM`, no retrain (v2, 18/08) | validation **88 % → 82 %** |
| v2 evaluated with v3's prompt instead of its own (31/08) | **−6 points**, same cause |

Both are recorded in `lora_config_v3.yaml`. This is why `router_system_v3.txt` and
`router_system_v4.txt` exist: each version's prompt is kept as an artefact of that version,
so an older adapter can still be evaluated on the text it was trained with. The same holds
for the size of `<last_jarvis>` (`ROUTER_LAST_JARVIS_CHARS`): it is part of the input
distribution, 600 for v3 (which never saw the block in training) and 2000 for v4.

### Guard rails now in place

- `ROUTER_SYSTEM` and `ROUTER_USER` are **excluded from `REFINABLE_PROMPTS`**. The
  prompt-refinement loop could otherwise propose a rewrite, and an approval writes the
  override live, with no restart and no retrain — exactly the −6 point gesture.
  `REFLECTION_PROMPT` tells the model so, and routes a wrong-routing observation to
  `alert_admin` instead.
- `test_le_prompt_du_routeur_correspond_a_son_dataset` compares `prompts_fr.ROUTER_SYSTEM`
  byte for byte with the frozen prompt of the **served** version —
  `RouterData/router_system_vN.txt`, N read from `ROUTER_MODEL_LOCAL`. Not with
  `train.jsonl`: that file holds the next version as soon as its dataset is built, long
  before it ships. The test skips when the artefact is absent (a fresh clone), and compares
  the **French** constant regardless of `JARVIS_LANG`, since the dataset is French.

---

## Version history

Each version changed **one axis**, deliberately: hyperparameters were held identical from
v1 through v3 so that a comparison means something. Every improvement came from the input.

| | Samples | What changed | Outcome |
|---|---|---|---|
| **v1** | 443 | labels merged from 5 heterogeneous routers | failed — dataset was 97-100 % `null` on every extraction field and 87 % `memory`; the model collapsed onto the majority class |
| **v2** | 698 | relabelled by the 35 B then arbitrated by hand; `memory` brought down 87 % → 44.8 %; every field ≥ 3.7 % | 88 % on its validation; no majority collapse, no length confound (84 % beyond 130 characters) |
| **v3** | 730 | topic coverage: +12 internal-state examples (CVE, vitals, backups), +12 on valuing an asset considered for purchase, +8 long messages to break the class/length correlation the rebalancing had introduced; `ROUTER_SYSTEM` gained one `{"intents":["web","portfolio"]}` example | 28/37 without context, 4/14 with; replaced by v4b |
| **v4** | 936 | output gains `web_query`, the search-engine query, on 100 % of `web` examples; input gains `<last_jarvis>` (none in v3's corpus), cut head + tail at 2000 characters; real messages with their antecedent, relabelled by the 35 B and reviewed by hand | 32/37, 12/14, but copied names and queries come out misspelt even with greedy decoding; not overfitting (the checkpoint at the validation minimum does worse) |
| **v4b** | 936 | v4 with LoRA scale 20 → 10, nothing else | 35/37, 14/14, names copied intact; same score after 6-bit quantisation; in production as `-v4b-6bit` |

v1's real weakness was never the tuning. v2's was not a collapse either — it was **topic
coverage**: out of 698 examples, zero concerned Jarvis's own technical state and zero
concerned evaluating an asset before buying it; `self` examples were only greetings and
`portfolio` only spoke of positions already held.

v3's weakness is the **antecedent**. The web search used to receive the raw message, so an
elliptic follow-up (“and second-hand, how much are they?”) reached the search engine without
its subject and brought back another domain entirely. v3 cannot fix that: it never saw
`<last_jarvis>` in training, and its corpus has no `web` example carrying a query.

v3 on the fixtures (16/12/2026, `-v3-6bit`): 32/37 without context on intents and fields,
28/37 once `web_query` is checked (it cannot emit one); 4/14 on the contextual fixtures, all
of its intents there being right but none of its queries present.

Hyperparameters, constant from v1 to v3: `fine_tune_type: lora`, `num_layers: 8`,
`batch_size: 4`, `iters: 550`, `learning_rate: 2e-4`, `optimizer: adamw`,
`max_seq_length: 2048`, rank 8, scale 20.0, dropout 0.05, `seed: 0`. v4 keeps them, except
`max_seq_length: 2560` (prompt + 2000-character `<last_jarvis>` would be cut at 2048) and
`iters` scaled to keep v3's ~3.35 epochs on a larger corpus. v4b also halves the scale
(`lora_config_v4b.yaml`): v4 must copy text from its input into `web_query`, and at
scale 20 the adapter distorts the copied tokens. Training always runs on
the **bf16** base; the deployment quantisation is decided afterwards, by measurement — the
memory of that decision is that 8-bit went to production and bf16 bought nothing.

## Evaluating

**The fixtures are the gate.** `fixtures_validation.jsonl`: 37 hand-written cases without
context — the real corpus barely contains `calendar`, `weather`, `gmail` or `briefing`
(2.0 %, 1.2 %, 0.1 %, 0.4 % of 856 messages), so a validation split drawn from it never
exercises those families at all. `fixtures_contexte.jsonl` (generated by
`fixtures_contexte.py`): cases with `<last_jarvis>`, on contexts absent from training,
including two over 2000 characters whose subject sits only in the head or only in the tail.
`web_query` is checked by required and forbidden terms, case- and accent-insensitive.
`build_dataset_v4.py` removes any (message, context) pair present in the fixtures.

**Never compare two versions on `valid.jsonl`.** It is a 10 % draw from the training pool,
so it changes between versions and the comparison means nothing.

```bash
cd /opt/jarvis/RouterData

# Each version judged with its own prompt and its own <last_jarvis> size
../venv/bin/python evaluer_routeur.py v3 /opt/jarvis/models/hub/Qwen2.5-1.5B-router-v3-6bit --version v3
../venv/bin/python evaluer_routeur.py v4 <bf16 base> --adapter adapters/qwen25-1.5b-router-v4 \
    --version v4 --contre eval_v3.json     # lists the cases fixed and the cases broken
```

## Retraining

The next version's prompt lives in `RouterData/router_system_vN.txt` and reaches
`prompts_fr.py` only at deployment: putting it there earlier would serve it to the outgoing
adapter at the next restart, out of distribution.

The v4 pipeline, in order:

1. `extraire_contextes.py` — real messages that had a previous turn, with Jarvis's reply
   recovered **in full** from `logs/prompts.log*` (samples logged before v4 kept only 600
   characters) → `contextes_reels.jsonl`. Integration-test messages are dropped.
2. `relabel_v4.py` — labels them with the 35 B **through the running service**
   (`/v1/raw`, priority `bg`, thinking budget 300): no second 23 GB copy, no downtime.
   Resumable. → `contextes_teacher.jsonl`.
3. `revue_v4.py` → `revue_v4.txt`: every `web` label and every disagreement with the
   production router, to be reviewed by hand; decisions go to `corrections_contexte.tsv`.
4. `build_dataset_v4.py` — v3 corpus (with `web_queries_v3.tsv`, hand-written; `web`
   examples whose antecedent was never logged are dropped) + reviewed contexts +
   `exemples_contextuels.py`. Refuses to write if a single `web` example lacks a query.
5. `entrainer_v4.py --essai 20` to measure the memory peak, then `entrainer_v4.py`. It caps
   MLX memory in-process (an uncapped run has already rebooted the machine) and scales
   `iters` to v3's epoch count.
6. `evaluer_routeur.py` on the fixtures, against `eval_v3.json`.
7. Merge, quantise, measure again — see the header of `lora_config_v4.yaml`.
8. **In one restart**: `ROUTER_SYSTEM` ← `router_system_v4.txt`, `ROUTER_MODEL_LOCAL` → the
   v4 model, `ROUTER_LAST_JARVIS_CHARS=2000`. The guard test then checks v4's frozen prompt.

## Files in `RouterData/`

| File | Role |
|---|---|
| `routing_samples.jsonl` | raw collector output — every routing decision logged in production, with `last_jarvis` up to 8000 characters since v4 |
| `routing_samples_arbitre.jsonl` | v2/v3 real corpus: relabelled by the 35 B, disagreements arbitrated by hand |
| `train.jsonl` + `valid.jsonl` → `jarvis-core/JarvisData/embed_router_corpus.jsonl` | the Tier 0 embedding prototypes (`EMBED_ROUTER_CORPUS`, **read by the service**, outside git because it holds real messages): real messages without context, simulated ones excluded, rebuilt by `scripts/build_embed_corpus.py`. Missing file = Tier 0 falls back to its 140 built-in phrases and threshold 0.74 |
| `exemples_simules.py` · `.jsonl` | hand-written examples for the families the real corpus lacks |
| `web_queries_v3.tsv` | hand-written `web_query` for every `web` example of the v3 corpus, or `EXCLURE` |
| `extraire_contextes.py` → `contextes_reels.jsonl` | real messages with their full antecedent |
| `relabel_v4.py` → `contextes_teacher.jsonl` | 35 B labels for them |
| `revue_v4.py` → `revue_v4.txt`, `corrections_contexte.tsv` | hand review of those labels |
| `exemples_contextuels.py` · `.jsonl` | hand-written examples with `<last_jarvis>` |
| `schema_v4.py` | single source for normalisation, target serialisation and the user turn |
| `build_dataset_v4.py` | assembles `train.jsonl` + `valid.jsonl` |
| `lora_config_v{3,4,4b}.yaml` · `entrainer_v4.py` | training configs (the header states what changed) and the memory-capped launcher |
| `router_system_v{3,4}.txt` | each version's frozen prompt |
| `evaluer_routeur.py` · `fixtures_validation.jsonl` · `fixtures_contexte.py` | evaluation |
| `check_frontiere.py` | boundary cases between `rag` and `memory` |
| `adapters/qwen25-1.5b-router-v4b/` | the LoRA adapter in production (`fused_bf16/` → `models/hub/Qwen2.5-1.5B-router-v4b-6bit`) |
| `adapters/qwen25-1.5b-router-v3/` · `-v4/` · `-v4-it423/` | previous adapters; v3 is the fallback |

## Where it sits in the request path

Tier 0 (`embed_router.py`, cosine similarity against pre-embedded examples) answers first
and settles most requests with no LLM at all. This router is **Tier 1**: it sees what
Tier 0 declined — a score below 0.74, or an ambiguity margin under 0.06 — and every **`web`
decision Tier 0 takes on a message that has a previous turn**. Tier 0 reads the message
alone, so it cannot name in a `web_query` what an elliptic follow-up refers to; its other
decisions stand, follow-ups included. A deferred decision is not logged as a Tier 0 sample. See
**[ARCHITECTURE.md](ARCHITECTURE.md)** for the four tiers and the router's output fields.

A router failure (timeout, parse error) sets every `use_*` flag to `False`: no context is
fetched and the primary model answers from the system prompt alone.
