#!/bin/bash
set -e
echo "=== Foresight Engine Startup ==="
echo "Python version: $(python --version)"
echo "Working dir: $(pwd)"
echo "Files in root:"
ls -la
echo ""
echo "Installing dependencies..."
pip install -r requirements.txt 2>&1 | tail -5
echo ""
echo "=== Starting server ==="
exec uvicorn run:app --host 0.0.0.0 --port $PORT
