"""Pytest configuration and fixtures for AeroMind tests."""

import sys
import os
from pathlib import Path

# Mock external dependencies that aren't needed for unit tests
# This must happen BEFORE any imports from the project
import types

# Create comprehensive mocks
def create_mock_module(name):
    """Create a mock module with common attributes."""
    mod = types.ModuleType(name)
    # Add common attributes that might be accessed
    if name == 'sentence_transformers':
        class MockSentenceTransformer:
            def __init__(self, *args, **kwargs):
                pass
            def encode(self, *args, **kwargs):
                return [[0.0] * 384]  # Mock embedding
        mod.SentenceTransformer = MockSentenceTransformer
    elif name == 'chromadb':
        class MockClient:
            def __init__(self, *args, **kwargs):
                pass
        mod.Client = MockClient
    elif name == 'ollama':
        class MockClient:
            def __init__(self, *args, **kwargs):
                pass
        class MockResponse:
            def __init__(self, *args, **kwargs):
                self.response = ""
            def __iter__(self):
                return iter([])
        mod.Client = MockClient
        mod.Response = MockResponse
    elif name == 'numpy':
        # Add basic numpy functions we might need
        class MockNDArray:
            def __init__(self, data):
                self.data = data
            def __getitem__(self, key):
                return self.data[key]
            def __len__(self):
                return len(self.data)
        mod.ndarray = MockNDArray
        mod.zeros = lambda *args, **kwargs: MockNDArray([[0.0] * 384])
    return mod

# Mock all external dependencies
for mod in ['ollama', 'chromadb', 'sentence_transformers', 'networkx', 'numpy', 'torch']:
    sys.modules.setdefault(mod, create_mock_module(mod))

# Add project root to path
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))
