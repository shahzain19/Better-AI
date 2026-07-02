"""
tools/executor.py — Safe code execution sandbox.
Replaces old tools.py. Adds timeout and stderr capture.
"""

import subprocess


def run_python(code: str, timeout: int = 10) -> dict:
    """
    Run a Python snippet in a subprocess.
    Returns {"stdout": ..., "stderr": ..., "ok": bool}
    """
    try:
        result = subprocess.run(
            ["python3", "-c", code],
            capture_output=True,
            text=True,
            timeout=timeout,
        )
        return {
            "stdout": result.stdout.strip(),
            "stderr": result.stderr.strip(),
            "ok": result.returncode == 0,
        }
    except subprocess.TimeoutExpired:
        return {"stdout": "", "stderr": "Execution timed out.", "ok": False}
    except Exception as e:
        return {"stdout": "", "stderr": str(e), "ok": False}
