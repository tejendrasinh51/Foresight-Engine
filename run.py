import os, sys, traceback
sys.path.insert(0, os.path.dirname(__file__))

try:
    from src.serving.app import app
except Exception as e:
    traceback.print_exc()
    print(f"FATAL: {e}", flush=True)
    raise
