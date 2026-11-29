"""
URL configuration for the StoryForge Django backend.

Routes:
    GET  /health                            → HealthView

    ── Auth ──────────────────────────────────────────────────────────────────
    POST /api/auth/register                 → RegisterView
    POST /api/auth/login                    → LoginView
    POST /api/auth/logout                   → LogoutView
    GET  /api/auth/me                       → MeView

    ── Story Generation ──────────────────────────────────────────────────────
    POST /api/stories/generate              → StoryGenerateView  (first chapter)
    POST /api/stories/continue              → StoryContinueView  (subsequent chapters)

    ── Story Library ─────────────────────────────────────────────────────────
    POST /api/library/save                  → SaveStoryView       (save private draft)
    GET  /api/library/public                → PublicStoriesView   (all public stories)
    GET  /api/library/my                    → MyStoriesView       (authenticated user's stories)
    POST /api/library/<id>/publish          → PublishStoryView    (toggle public/private)
    POST /api/library/<id>/like             → LikeStoryView       (like / unlike)
    GET  /api/library/<id>/comments         → StoryCommentsView   (list comments)
    POST /api/library/<id>/comments         → StoryCommentsView   (add comment)
"""

import os

os.environ.setdefault("DJANGO_SETTINGS_MODULE", "app.config")

from django.urls import path
from app.api.health import HealthView
from app.api.stories import StoryGenerateView
from app.api.continuation import StoryContinueView
from app.api.auth import LoginView, LogoutView, MeView, RefreshTokenView, RegisterView
from app.api.library import (
    LikeStoryView,
    MyStoriesView,
    PublicStoriesView,
    PublishStoryView,
    SaveStoryView,
    StoryCommentsView,
    StoryDetailView,
)

urlpatterns = [
    # Health check
    path("health", HealthView.as_view(), name="health"),

    # ── Auth ──────────────────────────────────────────────────────────────────
    path("api/auth/register",      RegisterView.as_view(),     name="auth-register"),
    path("api/auth/login",         LoginView.as_view(),        name="auth-login"),
    path("api/auth/logout",        LogoutView.as_view(),       name="auth-logout"),
    path("api/auth/me",            MeView.as_view(),           name="auth-me"),
    path("api/auth/token/refresh", RefreshTokenView.as_view(), name="auth-token-refresh"),

    # ── Story Generation ──────────────────────────────────────────────────────
    path("api/stories/generate", StoryGenerateView.as_view(), name="story-generate"),
    path("api/stories/continue", StoryContinueView.as_view(), name="story-continue"),

    # ── Story Library ─────────────────────────────────────────────────────────
    path("api/library/save",                 SaveStoryView.as_view(),     name="library-save"),
    path("api/library/public",               PublicStoriesView.as_view(), name="library-public"),
    path("api/library/my",                   MyStoriesView.as_view(),     name="library-my"),
    path("api/library/<int:story_id>",          StoryDetailView.as_view(),   name="library-detail"),
    path("api/library/<int:story_id>/publish",  PublishStoryView.as_view(),  name="library-publish"),
    path("api/library/<int:story_id>/like",     LikeStoryView.as_view(),     name="library-like"),
    path("api/library/<int:story_id>/comments", StoryCommentsView.as_view(), name="library-comments"),
]
