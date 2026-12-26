"""Write requirements.txt with the EXACT versions installed in your current venv (run inside the activated venv).

The model file is version-sensitive, so the cloud must install the same libraries you trained with.
    python pin_requirements.py
"""
import importlib.metadata as m

PKGS = ["pandas", "numpy", "scikit-learn", "xgboost", "lightgbm", "shap", "scipy", "matplotlib", "joblib",
        "pyarrow", "fastapi", "uvicorn", "pydantic", "httpx", "pytest", "streamlit", "altair", "requests"]
lines = [f"{p}=={m.version(p)}" for p in PKGS]
open("requirements.txt", "w").write("\n".join(lines) + "\n")
print("\n".join(lines))