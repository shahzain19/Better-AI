"""
cognition/router.py — Zero-compute task classifier (v0.7)

Keyword/pattern table replaces an LLM classification call.
Falls back to LLM only for ambiguous long questions (~10% of inputs).

Key design decisions:
  - Language names (python, java) only match when used in a programming
    context — prevents "who invented python" routing to coding.
  - Science patterns include specific vocabulary (photosynthesis, DNA)
    not just domain labels ("biology").
  - _REASON_YES check in scheduler takes priority over _REASON_NO,
    so "why does X?" always triggers reasoning even if it looks simple.
"""

import re
from functools import lru_cache

CATEGORIES = ("engineering", "coding", "science", "creative", "general")

_PATTERNS: list[tuple[str, list[str]]] = [
    ("coding", [
        # Language names — only in programming context
        r"\bpython\b.{0,40}(code|function|script|class|error|bug|import|module)\b",
        r"\b(code|program|script)\b.{0,30}(python|javascript|typescript|java)\b",
        r"\bjavascript\b", r"\btypescript\b", r"\bc\+\+\b", r"\bc#\b",
        r"\bgolang\b", r"\bkotlin\b", r"\bswift\b",
        r"\bfunction\b.{0,30}(def|return|parameter|argument)",
        r"\bclass\b.{0,30}(method|inherit|instance|object)",
        r"\bsql\b", r"\bbash script\b", r"\bshell script\b",
        r"\bdebug\b", r"\brefactor\b", r"\bunit test\b",
        r"\bgit\b.{0,20}(commit|push|pull|branch|merge)\b",
        r"\bdocker\b", r"\bkubernetes\b",
        r"\bnpm\b", r"\bpip install\b",
        r"\bdata structure\b", r"\btime complexity\b", r"\bspace complexity\b",
        r"\blinked list\b", r"\bbinary tree\b", r"\bhash map\b",
        r"\brecursion\b", r"\brecursive\b",
        r"\basync.{0,15}(await|function|code)\b",
        r"\bwrite .{0,30}function\b",
        r"\bhow (do|can) i (code|write|implement)\b",
        r"\brename .{0,30}(variable|function|method|class)\b",
        r"\bfix (this|the|my|a) .{0,30}(bug|error|issue)\b",
        r"\bimplement .{0,40}(algorithm|function|class|in python|in javascript)\b",
    ]),
    ("engineering", [
        r"\barchitecture\b", r"\bsystem design\b", r"\bscalabilit\b",
        r"\blatency\b", r"\bthroughput\b", r"\bload balanc\b",
        r"\bdatabase\b.{0,30}(design|scale|shard|index|query)\b",
        r"\bmicroservice\b", r"\bdistributed system\b", r"\bmessage queue\b",
        r"\bkafka\b", r"\bkubernetes\b.{0,20}(deploy|scale|cluster)\b",
        r"\binfrastructure\b", r"\btcp\b", r"\budp\b", r"\bdns\b",
        r"\bssl\b", r"\btls\b", r"\bdeployment\b", r"\bci[/\s]cd\b",
        r"\bmonitoring\b", r"\bobservabilit\b", r"\bdesign pattern\b",
        r"\bperformance\b.{0,20}(bottleneck|issue|problem)\b",
        r"\bmemory leak\b", r"\bcpu (usage|bottleneck)\b",
        r"\bbenchmark\b", r"\btrade.?off\b",
        r"\bsecurity\b", r"\bauthentication\b", r"\bauthorization\b",
        r"\bencryption\b",
        r"\brate limit\b", r"\bapi design\b", r"\brest api\b", r"\bgraphql\b",
        r"\bdesign (a|an|the) .{0,40}(system|service|api|architecture)\b",
        r"\bhow (to|do you) (design|build|architect|scale)\b",
        r"\bsharding\b", r"\breplication\b", r"\bcap theorem\b",
        r"\bevent.driven\b",
    ]),
    ("science", [
        # Biology
        r"\bphotosynthes\b", r"\bdna\b", r"\brna\b", r"\bprotein\b",
        r"\bevolution\b", r"\bgenetic\b", r"\becolog\b", r"\bneuroscience\b",
        r"\bbiology\b", r"\bvirus\b", r"\borganism\b", r"\bmetabolism\b",
        r"\brespiration\b", r"\bchlorophyll\b", r"\bmitosis\b",
        r"\becosystem\b", r"\bneuron\b", r"\bcell (division|membrane|cycle)\b",
        # Physics
        r"\bphysics\b", r"\bquantum\b", r"\brelativity\b",
        r"\bthermodynamic\b", r"\bgravit\b", r"\belectromagnet\b",
        r"\bphoton\b", r"\belectron\b", r"\bproton\b", r"\bneutron\b",
        r"\bnuclear\b", r"\bwave.particle\b", r"\batomic\b",
        # Chemistry
        r"\bchemistry\b", r"\bmolecule\b", r"\bcompound\b",
        r"\bchemical reaction\b", r"\bcatalyst\b",
        # Math (avoid colliding with general "what is math")
        r"\bcalculus\b", r"\balgebra\b", r"\bgeometry\b",
        r"\bprobabilit\b", r"\btheorem\b", r"\bderivative\b",
        r"\bintegral\b", r"\bprime number\b", r"\bfibonacci\b",
        r"\bstatistics\b",
        # CS/AI as science
        r"\bmachine learning\b", r"\bneural network\b", r"\bdeep learning\b",
        r"\bartificial intelligence\b", r"\bcosmolog\b", r"\bastronomy\b",
        r"\bhypothesis\b", r"\bscientific (method|experiment)\b",
        # Causal / mechanism questions (science explanation)
        r"\bhow does .{3,50} work\b",
        r"\bwhy does .{3,50}\b",
        r"\bwhat causes .{3,50}\b",
        r"\bexplain .{3,50}(process|mechanism|phenomenon|reaction)\b",
    ]),
    ("creative", [
        r"\bwrite (a |an )?(poem|story|essay|article|blog|script|song|letter|haiku|sonnet)\b",
        r"\bcreate .{0,25}(story|narrative|character|plot)\b",
        r"\bpoetry\b", r"\bfiction\b", r"\bnarrative\b", r"\bbrainstorm\b",
        r"\bideas? for\b", r"\bcreative writing\b", r"\bimagine\b",
        r"\bmetaphor\b", r"\banalog[yi]\b",
        r"\bwhat (would|could|might|should) .{0,30} (be|look|feel)\b",
    ]),
]


@lru_cache(maxsize=512)
def classify(question: str) -> str:
    """
    Classify into one of 5 categories.
    Zero LLM calls for ~90% of inputs.
    """
    q = question.lower().strip()

    for category, patterns in _PATTERNS:
        for pat in patterns:
            if re.search(pat, q):
                return category

    # Short questions with no category signal → general
    if len(q.split()) <= 6:
        return "general"

    # Ambiguous longer question → LLM fallback
    return _llm_classify(question)


def _llm_classify(question: str) -> str:
    """LLM fallback — called only when keyword matching fails."""
    from core.brain import think_silent
    cats = ", ".join(CATEGORIES)
    result = think_silent(
        f"Classify into exactly one of: {cats}\nQuestion: {question[:200]}\nOne word:",
        level="internal",
    ).strip().lower()
    for cat in CATEGORIES:
        if cat in result:
            return cat
    return "general"
