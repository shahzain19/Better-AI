"""Test suite for the symbolic solver."""

import pytest
from cognition.symbolic import (
    safe_eval,
    try_arithmetic,
    try_linear_equation,
    try_unit_conversion,
    try_date_arithmetic,
    try_constraint_check,
    try_boolean,
    try_symbolic,
)


class TestSafeEval:
    """Test safe AST expression evaluation."""

    @pytest.mark.parametrize("expr,expected", [
        ("2 + 2", 4),
        ("10 - 3", 7),
        ("4 * 5", 20),
        ("20 / 4", 5),
        ("2 ** 3", 8),
        ("10 % 3", 1),
        ("7 // 2", 3),
        ("-5", -5),
        ("+5", 5),
        ("3 + 4 * 2", 11),  # operator precedence
        ("(3 + 4) * 2", 14),
        ("sqrt(16)", 4),
        ("abs(-5)", 5),
        ("round(3.7)", 4),
        ("pi", 3.141592653589793),
        ("e", 2.718281828459045),
        ("sin(0)", 0),
        ("cos(0)", 1),
        ("log(10)", 2.302585092994046),
    ])
    def test_safe_eval_valid(self, expr, expected):
        """Test valid expressions are evaluated correctly."""
        result = safe_eval(expr)
        assert result is not None
        if isinstance(expected, float):
            assert abs(result - expected) < 1e-6, f"Expected {expected}, got {result}"
        else:
            assert result == expected, f"Expected {expected}, got {result}"

    @pytest.mark.parametrize("expr", [
        "import os",
        "__import__('os')",
        "open('/etc/passwd')",
        "exec('print(1)')",
        "eval('1+1')",
        "().__class__",
        "",  # empty
        "unknown_function()",
        "x + y",  # unknown variables
    ])
    def test_safe_eval_invalid(self, expr):
        """Test unsafe/invalid expressions return None."""
        result = safe_eval(expr)
        assert result is None, f"Unsafe expression should return None: {expr}"

    def test_safe_eval_division_by_zero(self):
        """Test division by zero returns None."""
        result = safe_eval("1 / 0")
        assert result is None

    def test_safe_eval_large_exponent(self):
        """Test large exponents return None."""
        result = safe_eval("2 ** 10000")
        assert result is None


class TestArithmetic:
    """Test arithmetic expression extraction and evaluation."""

    @pytest.mark.parametrize("question,expected", [
        ("what is 2 + 2", "4"),
        ("calculate 10 * 5", "50"),
        ("compute 100 / 4", "25"),
        ("evaluate 2 ** 8", "256"),
        ("what is 3.5 * 2", "7"),
        ("sqrt(144)", "12"),
        ("what is sin(0)", "0"),
    ])
    def test_try_arithmetic(self, question, expected):
        """Test arithmetic questions are solved correctly."""
        result = try_arithmetic(question)
        assert result == expected, f"Expected {expected}, got {result} for: {question}"

    def test_try_arithmetic_equations(self):
        """Test equations are not handled by arithmetic solver."""
        result = try_arithmetic("x + 3 = 7")
        assert result is None, "Equations should not be handled by arithmetic solver"


class TestLinearEquations:
    """Test linear equation solver."""

    @pytest.mark.parametrize("question,expected", [
        ("solve x + 3 = 7", "x = 4"),
        ("find x if x - 5 = 3", "x = 8"),
        ("what is x if x * 2 = 10", "x = 5"),
        ("solve 3 * x = 12", "x = 4"),
        ("x / 2 = 5", "x = 10"),
        ("5 + x = 9", "x = 4"),
        ("solve 2x = 8", "x = 4"),
    ])
    def test_try_linear_equation(self, question, expected):
        """Test linear equations are solved correctly."""
        result = try_linear_equation(question)
        assert result == expected, f"Expected {expected}, got {result} for: {question}"

    def test_linear_equation_division_by_zero(self):
        """Test division by zero is handled."""
        result = try_linear_equation("x * 0 = 5")
        assert "no solution" in result.lower()


class TestUnitConversion:
    """Test unit conversion solver."""

    @pytest.mark.parametrize("question,expected", [
        ("convert 5 km to miles", "3.10686 miles"),
        ("10 miles to km", "16.0934 km"),
        ("100 m to ft", "328.084 ft"),
        ("50 kg to lbs", "110.231 lbs"),
        ("1000 g to kg", "1 kg"),
        ("60 kmh to mph", "37.2823 mph"),
        ("100 mb to gb", "0.1 gb"),
        ("2 hours to minutes", "120 minutes"),
    ])
    def test_try_unit_conversion(self, question, expected):
        """Test unit conversions are calculated correctly."""
        result = try_unit_conversion(question)
        assert result is not None
        # Extract numeric part for comparison
        result_num = float(result.split()[0])
        expected_num = float(expected.split()[0])
        assert abs(result_num - expected_num) < 0.1, f"Expected {expected}, got {result}"

    @pytest.mark.parametrize("question", [
        "convert 100 c to f",
        "32 f to c",
        "0 c to k",
    ])
    def test_temperature_conversion(self, question):
        """Test temperature conversions."""
        result = try_unit_conversion(question)
        assert result is not None, f"Temperature conversion should work: {question}"

    def test_invalid_conversion(self):
        """Test invalid conversions return None."""
        result = try_unit_conversion("convert 5 apples to oranges")
        assert result is None


class TestDateArithmetic:
    """Test date arithmetic solver."""

    @pytest.mark.parametrize("question,expected_days", [
        ("days between Jan 5 2024 and March 12 2024", 67),
        ("how many days between January 1 2024 and December 31 2024", 365),
    ])
    def test_try_date_arithmetic(self, question, expected_days):
        """Test date difference calculations."""
        result = try_date_arithmetic(question)
        assert result is not None
        assert str(expected_days) in result, f"Expected {expected_days} days, got {result}"

    def test_invalid_date(self):
        """Test invalid dates return None."""
        result = try_date_arithmetic("days between Fbruary 30 2024 and March 12 2024")
        assert result is None


class TestConstraintCheck:
    """Test constraint/packing checker."""

    @pytest.mark.parametrize("question,expected", [
        ("can 3 items of size 4 fit in a bag of size 10", "No"),
        ("can 2 items of size 4 fit in a bag of size 10", "Yes"),
        ("3x4 fit in 10", "No"),
        ("2x4 fit in 10", "Yes"),
    ])
    def test_try_constraint_check(self, question, expected):
        """Test constraint checking logic."""
        result = try_constraint_check(question)
        assert result is not None
        assert expected in result, f"Expected '{expected}' in result, got: {result}"


class TestBoolean:
    """Test boolean expression evaluator."""

    @pytest.mark.parametrize("question,expected", [
        ("true AND false", "False"),
        ("true OR false", "True"),
        ("true AND true", "True"),
        ("false OR false", "False"),
        ("not true", "False"),
        ("not false", "True"),
        ("true AND false OR true", "True"),
        ("true XOR true", "False"),
        ("true XOR false", "True"),
    ])
    def test_try_boolean(self, question, expected):
        """Test boolean expressions are evaluated correctly."""
        result = try_boolean(question)
        assert result == expected, f"Expected {expected}, got {result} for: {question}"

    def test_invalid_boolean(self):
        """Test invalid boolean expressions return None."""
        result = try_boolean("true AND unknown")
        assert result is None


class TestSymbolicIntegration:
    """Test the main symbolic solver entry point."""

    def test_try_symbolic_arithmetic(self):
        """Test arithmetic routing."""
        result, solver = try_symbolic("what is 2 + 2")
        assert result == "4"
        assert solver == "arithmetic"

    def test_try_symbolic_equation(self):
        """Test equation routing."""
        result, solver = try_symbolic("solve x + 3 = 7")
        assert result == "x = 4"
        assert solver == "linear_eq"

    def test_try_symbolic_conversion(self):
        """Test unit conversion routing."""
        result, solver = try_symbolic("convert 5 km to miles")
        assert result is not None
        assert solver == "unit_convert"

    def test_try_symbolic_no_match(self):
        """Test questions with no symbolic solution."""
        result = try_symbolic("what is the meaning of life")
        assert result is None

    def test_solver_priority(self):
        """Test that solvers are tried in priority order."""
        # Arithmetic should be tried before equations
        result, solver = try_symbolic("what is 2 + 2")
        assert solver == "arithmetic"
        
        # Equations should be detected
        result, solver = try_symbolic("solve x + 3 = 7")
        assert solver == "linear_eq"
