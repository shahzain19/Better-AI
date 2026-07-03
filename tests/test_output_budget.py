"""Test suite for the output budget estimator."""

import pytest
from cognition.output_budget import estimate, estimate_from_plan


class TestOutputBudgetEstimate:
    """Test output budget estimation from questions."""

    def test_estimate_basic(self):
        """Test basic estimation returns reasonable values."""
        result = estimate("what is the meaning of life", "simple")
        assert isinstance(result, int)
        assert result >= 40  # OUTPUT_BUDGET_MIN
        assert result <= 300  # simple ceiling

    def test_estimate_respects_floor(self):
        """Test that estimate never goes below minimum."""
        result = estimate("hi", "simple")
        assert result >= 40

    def test_estimate_respects_ceiling(self):
        """Test that estimate respects ceiling for each level."""
        for level in ["simple", "medium", "complex"]:
            result = estimate("a" * 1000, level)  # Very long input
            assert result <= 2000  # Should be capped

    def test_estimate_short_signal(self):
        """Test short signal reduces budget."""
        short_questions = [
            "what is TCP",
            "who invented Python",
            "what is 2+2",
            "define recursion",
        ]
        for q in short_questions:
            result = estimate(q, "simple")
            assert result <= 80, f"Short question should have low budget: {q} → {result}"

    def test_estimate_math_signal(self):
        """Test math signal reduces budget for non-complex levels."""
        math_questions = [
            "what is 2 + 2",
            "calculate 10 * 5",
            "solve x + 3 = 7",
        ]
        for q in math_questions:
            result = estimate(q, "simple")
            assert result <= 120, f"Math question should have moderate budget: {q} → {result}"

    def test_estimate_code_signal(self):
        """Test code signal increases budget."""
        code_questions = [
            "write a function to sort a list",
            "implement a binary search",
            "create a class for user management",
        ]
        for q in code_questions:
            result = estimate(q, "complex")
            # Compare with similar length non-code question
            base_result = estimate("explain the concept of " + "word " * 10, "complex")
            assert result > base_result, f"Code question should have higher budget: {q}"

    def test_estimate_list_signal(self):
        """Test list signal increases budget."""
        list_questions = [
            "list the steps to install Python",
            "enumerate the differences between SQL and NoSQL",
            "compare the pros and cons of microservices",
        ]
        for q in list_questions:
            result = estimate(q, "medium")
            # Should be higher than similar length non-list question
            base_result = estimate("explain the concept of " + "word " * 10, "medium")
            assert result > base_result, f"List question should have higher budget: {q}"

    def test_estimate_category_adjustment(self):
        """Test category-based budget adjustments."""
        base_question = "explain the concept of testing in software development"
        
        creative_result = estimate(base_question, "simple", "creative")
        general_result = estimate(base_question, "simple", "general")
        coding_result = estimate(base_question, "simple", "coding")
        
        assert creative_result > general_result, "Creative should have higher budget"
        assert coding_result > general_result, "Coding should have higher budget"

    def test_estimate_word_count_multiplier(self):
        """Test that longer questions get higher budgets."""
        short = "what is TCP"
        long = "what is TCP and how does it work in the context of modern networking protocols"
        
        short_result = estimate(short, "simple")
        long_result = estimate(long, "simple")
        
        assert long_result > short_result, "Longer question should have higher budget"

    def test_estimate_level_scaling(self):
        """Test that different levels have different budgets."""
        question = "explain the concept of distributed systems"
        
        simple_result = estimate(question, "simple")
        medium_result = estimate(question, "medium")
        complex_result = estimate(question, "complex")
        
        assert simple_result <= medium_result <= complex_result, \
            "Higher levels should have higher budgets"

    def test_estimate_plan_based(self):
        """Test estimation from plan text."""
        plan = """
        1. Analyze the requirements
        2. Design the architecture
        3. Implement the solution
        4. Test the implementation
        """
        result = estimate_from_plan(plan, "complex")
        assert isinstance(result, int)
        assert result >= 40  # minimum
        # Should scale with step count
        assert result > 40  # more than minimum for 4 steps

    def test_estimate_plan_empty(self):
        """Test estimation from empty plan."""
        result = estimate_from_plan("", "simple")
        assert result == 40  # minimum for no steps

    def test_estimate_plan_single_step(self):
        """Test estimation from single-step plan."""
        plan = "1. Implement the solution"
        result = estimate_from_plan(plan, "simple")
        assert result >= 40
        assert result <= 120  # single step should be reasonable

    def test_estimate_plan_many_steps(self):
        """Test estimation from multi-step plan."""
        plan = "\n".join([f"{i}. Step {i}" for i in range(1, 20)])
        result = estimate_from_plan(plan, "complex")
        assert result > 500  # many steps should require more tokens
        assert result <= 2000  # but should be capped

    def test_estimate_plan_respects_ceiling(self):
        """Test plan-based estimation respects ceiling."""
        many_steps = "\n".join([f"{i}. Step {i}" for i in range(1, 100)])
        result = estimate_from_plan(many_steps, "complex")
        assert result <= 2000  # complex ceiling

    def test_estimate_consistency(self):
        """Test that estimates are consistent for identical inputs."""
        question = "what is the meaning of life"
        result1 = estimate(question, "simple")
        result2 = estimate(question, "simple")
        assert result1 == result2, "Estimates should be consistent"

    def test_estimate_no_negative(self):
        """Test that estimates are never negative."""
        result = estimate("", "simple")
        assert result >= 0

    def test_estimate_max_cap(self):
        """Test that estimates respect NUM_PREDICT hard cap."""
        # Very long question with code signals
        long_code = "write " + "code " * 1000 + "for a complex system"
        result = estimate(long_code, "complex")
        assert result <= 1800  # NUM_PREDICT for complex
