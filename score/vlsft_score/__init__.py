"""M5 scoring: the RadEval scoring environment's own code (DLProject planning/specs/M5.md v1.0).

Two layers (spec §2.3):
- core modules import only the standard library, NumPy, PyYAML and ``vlsft``;
- shell modules (``green_run``, ``radeval_run``, ``radgraph_run``, ``chexbert_run``, ``scorers``)
  import RadEval, torch, transformers or scikit-learn only inside functions.
"""
