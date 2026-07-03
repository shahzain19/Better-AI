"""Test suite for the router classifier and scheduler."""

import pytest
from cognition.router import classify
from cognition.scheduler import schedule


class TestRouterClassification:
    """Test router classification accuracy."""

    @pytest.mark.parametrize("question,expected_category", [
        # Meta/conversation → general
        ("what were we talking about in the previous chats", "general"),
        ("summarize our conversation", "general"),
        ("what did we discuss earlier", "general"),
        ("remind me what I asked before", "general"),
        
        # Simple factual lookups
        ("what is TCP", "engineering"),
        ("what is photosynthesis", "science"),
        ("who invented Python", "general"),
        ("what is 2+2", "general"),
        ("define recursion", "coding"),
        ("what does SQL stand for", "coding"),
        ("tell me about machine learning", "science"),
        
        # Complex questions
        ("explain why TCP uses a 3-way handshake", "engineering"),
        ("how does photosynthesis work", "science"),
        ("what are the pros and cons of microservices", "engineering"),
        ("compare quicksort vs mergesort", "coding"),
        ("design a rate limiter", "engineering"),
        ("why does gravity pull objects down", "science"),
        
        # Coding questions
        ("write a Python function to sort a list", "coding"),
        ("how do I fix this bug in my code", "coding"),
        ("implement a binary search in JavaScript", "coding"),
        ("debug this function", "coding"),
        
        # Creative questions
        ("write a poem about the ocean", "creative"),
        ("create a short story about a robot", "creative"),
        ("brainstorm names for a fantasy character", "creative"),
        
        # General questions
        ("what should I do today", "general"),
        ("can you help me", "general"),
        ("is it going to rain", "general"),
        ("what's the best way to learn", "general"),
        
        # Edge cases
        ("how does billing work", "general"),  # not science
        ("how does this function work", "coding"),  # not science
        ("who invented python", "general"),  # not coding (no programming context)
        ("python code for sorting", "coding"),  # YES coding (explicit context)
    ])
    def test_classification(self, question, expected_category):
        """Test that questions are classified into the correct category."""
        result = classify(question)
        assert result == expected_category, f"Expected '{expected_category}', got '{result}' for: {question}"

    def test_categories_covered(self):
        """Test that all expected categories are supported."""
        from cognition.router import CATEGORIES
        assert set(CATEGORIES) == {"engineering", "coding", "science", "creative", "general"}


class TestScheduler:
    """Test scheduler profile selection and reasoning gate."""

    @pytest.mark.parametrize("question,expected_mode,expected_reasoning", [
        # Meta/conversation → general/fast, no reasoning
        ("what were we talking about in the previous chats", "fast", False),
        ("summarize our conversation", "fast", False),
        ("what did we discuss earlier", "fast", False),
        
        # Simple factual lookups → correct category, NO reasoning
        ("what is TCP", "deep", False),
        ("what is photosynthesis", "medium", False),
        ("who invented Python", "fast", False),
        ("what is 2+2", "fast", False),
        ("define recursion", "deep", False),
        ("what does SQL stand for", "deep", False),
        
        # Complex questions → correct category WITH reasoning
        ("explain why TCP uses a 3-way handshake", "deep", True),
        ("how does photosynthesis work", "medium", True),
        ("what are the pros and cons of microservices", "deep", True),
        ("compare quicksort vs mergesort", "deep", True),
        ("design a rate limiter", "deep", True),
        ("why does gravity pull objects down", "medium", True),
        
        # Coding questions
        ("write a Python function to sort a list", "deep", True),
        ("how do I fix this bug in my code", "deep", True),
        ("implement a binary search in JavaScript", "deep", True),
        ("debug this function", "deep", False),
        
        # Creative → creative, no reasoning
        ("write a poem about the ocean", "medium", False),
        ("create a short story about a robot", "medium", False),
        ("brainstorm names for a fantasy character", "medium", False),
        
        # General questions → general/fast
        ("what should I do today", "fast", False),
        ("can you help me", "fast", False),
        ("is it going to rain", "fast", False),
        
        # Edge cases
        ("how does billing work", "fast", False),
        ("how does this function work", "deep", True),
    ])
    def test_schedule_profile(self, question, expected_mode, expected_reasoning):
        """Test that scheduler selects correct profile and reasoning gate."""
        profile = schedule(question)
        assert profile["mode"] == expected_mode, f"Expected mode '{expected_mode}', got '{profile['mode']}' for: {question}"
        assert profile["reasoning"] == expected_reasoning, f"Expected reasoning={expected_reasoning}, got {profile['reasoning']} for: {question}"

    def test_profile_structure(self):
        """Test that all profiles have required keys."""
        profile = schedule("test question")
        required_keys = {"mode", "memory", "reasoning", "critic", "category"}
        assert required_keys.issubset(profile.keys()), f"Profile missing required keys: {profile}"

    def test_reasoning_gate_short_questions(self):
        """Test that short questions (≤8 words) skip reasoning."""
        short_questions = [
            "what is TCP",
            "who invented Python",
            "what is 2+2",
            "define recursion",
        ]
        for question in short_questions:
            profile = schedule(question)
            # Even in deep categories, short questions should skip reasoning
            if profile["category"] in ("engineering", "coding", "science"):
                assert profile["reasoning"] is False, f"Short question should skip reasoning: {question}"
