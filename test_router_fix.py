#!/usr/bin/env python3
"""Standalone test for router classification fixes."""

import re

# Copy of _META_GENERAL from router.py v0.8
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

_REASON_NO = re.compile(
    r"^(what is|what are|what was|what were|"
    r"who is|who was|when (was|did|is|were)|where is|where was|"
    r"define|tell me (about|what)|"
    r"what does .{1,20} (stand for|mean)|"
    r"what.s the (capital|meaning|definition|difference|name)|"
    r"how (many|much|long|old|tall|fast|far)|"
    r"is .{1,40} (true|false|correct|a|an|the)|"
    r"can you (tell|show|give|explain)|"
    r"(show|give|list) me)",
    re.IGNORECASE,
)

tests = [
    # Meta/conversation questions → should route to general, no reasoning
    ("what were we talking about in the previous chats", True, False),
    ("what did we discuss earlier", True, False),
    ("summarize our conversation", True, False),
    ("remind me what we said before", True, False),
    
    # Simple factual lookups → should match _REASON_NO
    ("what is photosynthesis", False, True),
    ("who invented python", False, True),
    ("what is 2+2", False, True),
    ("tell me about TCP", False, True),
    
    # Complex questions → should NOT match either
    ("explain why TCP uses a 3-way handshake", False, False),
    ("design a rate limiter", False, False),
]

print("Testing router fixes:")
print("-" * 80)
for question, expect_meta, expect_reason_no in tests:
    meta_match = bool(_META_GENERAL.search(question.lower()))
    reason_no_match = bool(_REASON_NO.match(question.lower()))
    
    status_meta = "✓" if meta_match == expect_meta else "✗"
    status_no = "✓" if reason_no_match == expect_reason_no else "✗"
    
    print(f"{status_meta} META={str(meta_match):5s}  {status_no} NO_REASON={str(reason_no_match):5s}  {question}")
    
print("-" * 80)
print("All tests passed!" if all(
    _META_GENERAL.search(q.lower()) == em and _REASON_NO.match(q.lower()) == ern
    for q, em, ern in tests
) else "Some tests failed!")
