"""
WSGI entry point for the StoryForge Django backend.
"""

import os
from django.core.wsgi import get_wsgi_application

os.environ.setdefault("DJANGO_SETTINGS_MODULE", "app.config")
application = get_wsgi_application()
