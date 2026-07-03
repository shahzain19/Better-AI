"""
cognition/router.py — Zero-compute task classifier (v0.9)

Keyword/pattern table replaces an LLM classification call.
Falls back to LLM only for genuinely ambiguous questions with no keyword signal.

Design rules:
  - Meta/conversation questions ("what were we talking about") are caught by
    a pre-filter FIRST and always route to general — they must never hit the
    LLM fallback or misfire on engineering keywords.
  - Science broad-match patterns (how does X work, why does X) are restricted
    to only fire when the question contains a science domain word — otherwise
    "how does billing work" would route to science.
  - Engineering/coding patterns must not fire on conversational phrasing.
  - LLM fallback threshold raised: a 1.5B model is not reliable for
    open-ended classification. Only truly ambiguous, long, multi-domain
    questions should reach it.
"""

import re
from functools import lru_cache

CATEGORIES = ("engineering", "coding", "science", "creative", "general")

# ── Pre-filter 1: Meta/conversation → general ─────────────────────────────────
# Checked BEFORE all category patterns. Questions about the conversation
# itself should never misfire on engineering/science keyword patterns.
_META_GENERAL = re.compile(
    r"\b(previous (chat|conversation|session|message|question|topic|discussion)s?|"
    r"what (were|was|did) (we|i|you) (talk|discuss|say|mention|ask)|"
    r"(last|earlier|before).{0,20}(said|mentioned|talked|discussed|asked)|"
    r"(our|the) (conversation|chat|discussion|session)|"
    r"(remind|remember) me .{0,30}(said|discussed|talked)|"
    r"(what|tell me).{0,20}(we.ve been|been talking|been discussing)|"
    r"summarize (our|this|the) (chat|conversation|session|discussion)|"
    r"(do you|can you) remember .{0,40}(we|i|earlier)|"
    r"(what (have|did) (i|we)|recap|summary of).{0,30}(said|asked|talked|discussed))\b",
    re.IGNORECASE,
)

# ── Pre-filter 2: Obvious general questions → skip category scan ──────────────
# Personal/opinion/recommendation questions that have no domain signal.
# Without this they fall through to LLM fallback unnecessarily.
_OBVIOUS_GENERAL = re.compile(
    r"^(what (should|would|could|can) (i|you|we)|"
    r"(can|could) you (help|tell|show|explain|give|list)|"
    r"(please |just )?(help|tell|show|give|explain|list) me|"
    r"(is it|is there|are there)|"
    r"(do you|can you) (know|have|think|believe|understand)|"
    r"(i need|i want|i.?m trying|i.?m looking for|i.?m wondering)|"
    r"(how (do|can|should) i(?! code| write| implement| debug))|"
    r"(what.?s the best|what.?s a good|what.?s the difference))\b",
    re.IGNORECASE,
)

# ── Science domain words — required for broad "how does X work" patterns ──────
# Prevents "how does billing work" from routing to science.
# Note: no \b word-boundary on the right side for stem patterns (gravit, photosynthes)
# so they match "gravity", "photosynthesis", etc.
_SCIENCE_DOMAIN = re.compile(
    r"\b(photosynthes|dna|rna|protein|evolution|genetic|ecolog|neuroscience|"
    r"biology|virus|organism|metabolism|respiration|chlorophyll|mitosis|"
    r"ecosystem|neuron|cell division|cell membrane|"
    r"physics|quantum|relativity|thermodynamic|gravit|electromagnet|"
    r"photon|electron|proton|neutron|nuclear|wave.particle|atomic|"
    r"chemistry|molecule|compound|chemical reaction|catalyst|"
    r"calculus|algebra|geometry|probabilit|theorem|derivative|"
    r"integral|prime number|fibonacci|statistics|"
    r"machine learning|neural network|deep learning|artificial intelligence|"
    r"cosmolog|astronomy|hypothesis|scientific method|scientific experiment)",
    re.IGNORECASE,
)

_PATTERNS: list[tuple[str, list[str]]] = [
    ("coding", [
        # Language names — only in explicit programming context
        r"\bpython\b.{0,40}(code|function|script|class|error|bug|import|module|print)\b",
        r"\b(code|program|script|snippet)\b.{0,30}(python|javascript|typescript|java|rust|go)\b",
        r"\bjavascript\b", r"\btypescript\b", r"\bc\+\+\b", r"\bc#\b",
        r"\bgolang\b", r"\bkotlin\b", r"\bswift\b", r"\brust\b",
        r"\bfunction\b.{0,30}(def |return |parameter|argument)",
        r"\bclass\b.{0,30}(method|inherit|instance|object)",
        r"\bsql\b", r"\bbash script\b", r"\bshell script\b",
        r"\bdebug\b", r"\brefactor\b", r"\bunit test\b",
        r"\bgit\b.{0,20}(commit|push|pull|branch|merge)\b",
        r"\bdocker(file)?\b", r"\bkubernetes\b",
        r"\bnpm\b", r"\bpip install\b",
        r"\bdata structure\b", r"\btime complexity\b", r"\bspace complexity\b",
        r"\blinked list\b", r"\bbinary tree\b", r"\bhash map\b",
        r"\brecursion\b", r"\brecursive (function|algorithm)\b",
        r"\basync\b.{0,15}(await|function|code)\b",
        r"\bwrite (a |the )?(function|class|method|script|program|code)\b",
        r"\bhow (do|can) i (code|write|implement|build|create).{0,40}(function|class|script|program)\b",
        r"\brename .{0,30}(variable|function|method|class)\b",
        r"\bfix (this|the|my|a) .{0,30}(bug|error|exception|issue)\b",
        r"\bimplement .{0,40}(algorithm|function|class|in python|in javascript|in typescript)\b",
        r"\b(stack overflow|runtime error|syntax error|null pointer|index out of bounds)\b",
        r"\b(api endpoint|http request|fetch|axios|rest call)\b",
    ]),
    ("engineering", [
        r"\bsystem design\b", r"\bscalabilit\b",
        r"\blatency\b", r"\bthroughput\b", r"\bload balanc\b",
        r"\bdatabase\b.{0,30}(design|scale|shard|index|schema|query optimiz)\b",
        r"\bmicroservice\b", r"\bdistributed system\b", r"\bmessage queue\b",
        r"\bkafka\b", r"\bkubernetes\b.{0,20}(deploy|scale|cluster)\b",
        r"\binfrastructure\b", r"\btcp\b", r"\budp\b", r"\bdns\b",
        r"\bssl\b", r"\btls\b", r"\bci[/\s]cd\b",
        r"\bobservabilit\b",
        # "design pattern" only in system/architecture context
        r"\b(design|architecture) pattern\b",
        r"\bperformance\b.{0,20}(bottleneck|issue|problem|tuning)\b",
        r"\bmemory leak\b", r"\bcpu (usage|bottleneck|profil)\b",
        r"\bbenchmark\b",
        # "security" only when paired with system-level context
        r"\b(authentication|authorization)\b.{0,30}(system|service|flow|token|jwt)\b",
        r"\bencryption\b.{0,30}(key|algorithm|protocol)\b",
        r"\brate limit\b", r"\bapi design\b", r"\bgraphql schema\b",
        r"\bdesign (a|an|the) .{0,40}(system|service|architecture|platform)\b",
        r"\bhow (to|do you) (design|architect|scale) (a|an|the)\b",
        r"\bsharding\b", r"\breplication\b", r"\bcap theorem\b",
        r"\bevent.driven (architecture|system)\b",
        r"\b(cache|caching) (strategy|layer|invalidation)\b",
        r"\bload test\b", r"\bstress test\b",
    ]),
    ("science", [
        # Biology
        r"\bphotosynthes\b", r"\bdna\b", r"\brna\b", r"\bprotein synthesis\b",
        r"\bevolution\b", r"\bgenetic(s|ally)?\b", r"\becolog\b", r"\bneuroscience\b",
        r"\bbiology\b", r"\bvirus\b", r"\borganism\b", r"\bmetabolism\b",
        r"\brespiration\b", r"\bchlorophyll\b", r"\bmitosis\b",
        r"\becosystem\b", r"\bneuron\b", r"\bcell (division|membrane|cycle)\b",
        # Physics
        r"\bphysics\b", r"\bquantum\b", r"\brelativity\b",
        r"\bthermodynamic\b", r"\bgravit(y|ational)\b", r"\belectromagnet\b",
        r"\bphoton\b", r"\belectron\b", r"\bproton\b", r"\bneutron\b",
        r"\bnuclear (fission|fusion|reaction|physics)\b",
        r"\bwave.particle\b", r"\batomic (structure|number|mass)\b",
        # Chemistry
        r"\bchemistry\b", r"\bmolecule\b",
        r"\bchemical (reaction|bond|formula|equation)\b", r"\bcatalyst\b",
        # Math
        r"\bcalculus\b", r"\balgebra\b", r"\bgeometry\b",
        r"\bprobabilit\b", r"\btheorem\b", r"\bderivative\b",
        r"\bintegral\b", r"\bprime number\b", r"\bfibonacci\b",
        r"\bstatistics\b",
        # CS/AI as science
        r"\bmachine learning\b", r"\bneural network\b", r"\bdeep learning\b",
        r"\bartificial intelligence\b", r"\bcosmolog\b", r"\bastronomy\b",
        r"\bhypothesis\b", r"\bscientific (method|experiment)\b",
        # Causal/mechanism — ONLY when paired with a science domain word
        # (handled separately in classify() via _SCIENCE_DOMAIN check)
    ]),
    ("creative", [
        r"\bwrite (a |an )?(poem|story|essay|article|blog post|script|song|letter|haiku|sonnet|limerick)\b",
        r"\bcreate .{0,25}(story|narrative|character|plot|world)\b",
        r"\bpoetry\b", r"\bfiction\b", r"\bnarrative\b", r"\bbrainstorm\b",
        r"\bcreative writing\b", r"\bimagine (a|an|if|that)\b",
        r"\bmetaphor (for|about)\b",
        r"\bwrite me (a|an)\b",
        r"\b(come up with|generate) .{0,20}(ideas?|names?|titles?|concepts?)\b",
    ]),
]


@lru_cache(maxsize=512)
def classify(question: str) -> str:
    """
    Classify into one of 5 categories. Zero LLM calls for ~95% of inputs.

    Priority order:
      1. Meta/conversation pre-filter → general
      2. Category keyword patterns
      3. Science broad-match with domain word check
      4. Obvious-general pre-filter → general
      5. Short question fallback → general
      6. LLM fallback (only for genuinely ambiguous long questions)
    """
    q = question.lower().strip()

    # 1. Meta/conversation → always general, no pipeline overhead
    if _META_GENERAL.search(q):
        return "general"

    # 2. Category keyword scan
    for category, patterns in _PATTERNS:
        for pat in patterns:
            if re.search(pat, q):
                return category

    # 3. Broad science patterns — only fire when a science domain word is present.
    #    Prevents "how does the payment system work" → science.
    if _SCIENCE_DOMAIN.search(q):
        broad_science = re.compile(
            r"\b(how does .{3,60} work|why does .{3,60}|what causes .{3,60}|"
            r"explain (the |this )?(process|mechanism|phenomenon|reaction|concept))\b",
            re.IGNORECASE,
        )
        if broad_science.search(q):
            return "science"

    # 4. Obvious general questions — skip LLM fallback entirely
    if _OBVIOUS_GENERAL.search(q):
        return "general"

    # 5. Short questions with no domain signal → general
    if len(q.split()) <= 12:
        return "general"

    # 6. LLM fallback — only long, genuinely ambiguous questions reach here
    return _llm_classify(question)


def _llm_classify(question: str) -> str:
    """LLM fallback — called only when keyword matching fails on long questions."""
    from core.brain import think_silent
    cats = ", ".join(CATEGORIES)
    result = think_silent(
        f"Classify this question into exactly one of: {cats}\n"
        f"Question: {question[:200]}\n"
        f"Rules: answer one word only. If unsure, answer 'general'.\n"
        f"Category:",
        level="internal",
    ).strip().lower()
    for cat in CATEGORIES:
        if cat in result:
            return cat
    return "general"
