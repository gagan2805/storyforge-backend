#!/usr/bin/env python
"""
run.py — Convenience script to start the StoryForge Django development server.

Usage:
    python run.py              # starts on http://127.0.0.1:8000
    python run.py 8080         # starts on port 8080
"""

import os
import sys

os.environ.setdefault("DJANGO_SETTINGS_MODULE", "app.config")

if __name__ == "__main__":
    from django.core.management import execute_from_command_line

    port = sys.argv[1] if len(sys.argv) > 1 else "8000"
    argv = ["manage.py", "runserver", f"0.0.0.0:{port}"]
    execute_from_command_line(argv)
