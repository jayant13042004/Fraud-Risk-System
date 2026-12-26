import importlib.metadata as m
pk = ["pandas", "numpy", "scikit-learn", "xgboost", "shap", "scipy",
      "matplotlib", "joblib", "pyarrow", "fastapi", "uvicorn", "pydantic"]
open("requirements-api.txt", "w").write("\n".join(f"{p}=={m.version(p)}" for p in pk) + "\n")