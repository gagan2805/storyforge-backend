"""
Story Library API views.

Endpoints
---------
POST   /api/library/save                    → Save a generated story (private by default)
POST   /api/library/<story_id>/publish      → Toggle story to public
GET    /api/library/public                  → All public stories (paginated, newest first)
GET    /api/library/my                      → All stories owned by the authenticated user
POST   /api/library/<story_id>/like         → Like / unlike a public story (toggle)
POST   /api/library/<story_id>/comments     → Add a comment to a public story
GET    /api/library/<story_id>/comments     → Get all comments for a story

Authentication
--------------
All write endpoints require: Authorization: Bearer <access_token>
GET /api/library/public is open to everyone.
GET /api/library/<story_id>/comments is open if the story is public.
"""

import logging
from datetime import datetime, timezone

from django.db import IntegrityError
from rest_framework import status
from rest_framework.request import Request
from rest_framework.response import Response
from rest_framework.views import APIView

from app.models import SavedStory, StoryComment, StoryLike
from app.schemas.library import (
    AddCommentRequestSerializer,
    CommentSerializer,
    SaveStoryRequestSerializer,
    StoryDetailSerializer,
    StoryListSerializer,
)
from app.api.auth import get_user_from_request

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _require_auth(request: Request):
    """
    Extract authenticated user from request.
    Returns (user, None) on success, or (None, Response) with 401 on failure.
    """
    user = get_user_from_request(request)
    if user is None:
        return None, Response(
            {"error": "Authentication required."},
            status=status.HTTP_401_UNAUTHORIZED,
        )
    return user, None


def _get_story_or_404(story_id: int):
    """
    Fetch a SavedStory by PK.
    Returns (story, None) or (None, Response 404).
    """
    try:
        return SavedStory.objects.get(pk=story_id), None
    except SavedStory.DoesNotExist:
        return None, Response(
            {"error": "Story not found."},
            status=status.HTTP_404_NOT_FOUND,
        )


# ---------------------------------------------------------------------------
# 1. Save Story  —  POST /api/library/save
# ---------------------------------------------------------------------------

class SaveStoryView(APIView):
    """
    POST /api/library/save

    Save a generated story to the authenticated user's private library.

    Headers:
        Authorization: Bearer <access_token>

    Body (JSON):
        {
            "title":     "Luna's Fantasy Adventure",
            "content":   "Once upon a time…",
            "genre":     "Fantasy",       # optional
            "character": "Luna",          # optional
            "setting":   "Magical Forest",# optional
            "tone":      "Adventure"      # optional
        }

    Response 201:
        { "message": "Story saved.", "story": { …StoryDetail… } }
    """

    authentication_classes = []
    permission_classes = []

    def post(self, request: Request) -> Response:
        user, err = _require_auth(request)
        if err:
            return err

        serializer = SaveStoryRequestSerializer(data=request.data)
        if not serializer.is_valid():
            return Response(
                {"error": "Invalid data.", "detail": serializer.errors},
                status=status.HTTP_400_BAD_REQUEST,
            )

        d = serializer.validated_data
        story = SavedStory.objects.create(
            author=user,
            title=d["title"],
            content=d["content"],
            genre=d.get("genre", ""),
            character=d.get("character", ""),
            setting=d.get("setting", ""),
            tone=d.get("tone", ""),
            is_public=False,
        )

        logger.info("User %s saved story #%d '%s'", user.email, story.pk, story.title)
        return Response(
            {"message": "Story saved.", "story": StoryDetailSerializer(story).data},
            status=status.HTTP_201_CREATED,
        )


# ---------------------------------------------------------------------------
# 2. Publish Story  —  POST /api/library/<story_id>/publish
# ---------------------------------------------------------------------------

class PublishStoryView(APIView):
    """
    POST /api/library/<story_id>/publish

    Toggle a story's visibility between private and public.
    Only the story's author may call this.

    Response 200:
        { "message": "Story published." | "Story unpublished.", "story": { … } }
    """

    authentication_classes = []
    permission_classes = []

    def post(self, request: Request, story_id: int) -> Response:
        user, err = _require_auth(request)
        if err:
            return err

        story, err = _get_story_or_404(story_id)
        if err:
            return err

        if story.author_id != user.pk:
            return Response(
                {"error": "You do not have permission to modify this story."},
                status=status.HTTP_403_FORBIDDEN,
            )

        # Toggle
        story.is_public = not story.is_public
        if story.is_public and story.published_at is None:
            story.published_at = datetime.now(tz=timezone.utc)
        story.save(update_fields=["is_public", "published_at"])

        verb = "published" if story.is_public else "unpublished"
        logger.info("User %s %s story #%d", user.email, verb, story.pk)
        return Response(
            {"message": f"Story {verb}.", "story": StoryDetailSerializer(story).data},
            status=status.HTTP_200_OK,
        )


# ---------------------------------------------------------------------------
# 3. Get All Public Stories  —  GET /api/library/public
# ---------------------------------------------------------------------------

class PublicStoriesView(APIView):
    """
    GET /api/library/public

    Returns all publicly published stories, newest first.
    Open to all — no authentication required.

    Optional query params:
        ?genre=Fantasy
        ?page=1&page_size=20   (default page_size=20, max 100)
    """

    authentication_classes = []
    permission_classes = []

    def get(self, request: Request) -> Response:
        qs = SavedStory.objects.filter(is_public=True).select_related("author")

        # Optional genre filter
        genre = request.query_params.get("genre")
        if genre:
            qs = qs.filter(genre__iexact=genre)

        # Simple manual pagination
        try:
            page      = max(1, int(request.query_params.get("page", 1)))
            page_size = min(100, max(1, int(request.query_params.get("page_size", 20))))
        except ValueError:
            page, page_size = 1, 20

        total  = qs.count()
        offset = (page - 1) * page_size
        stories = qs[offset: offset + page_size]

        return Response(
            {
                "total":     total,
                "page":      page,
                "page_size": page_size,
                "stories":   StoryListSerializer(stories, many=True).data,
            },
            status=status.HTTP_200_OK,
        )


# ---------------------------------------------------------------------------
# 4. Get User's Stories  —  GET /api/library/my
# ---------------------------------------------------------------------------

class MyStoriesView(APIView):
    """
    GET /api/library/my

    Returns all stories belonging to the authenticated user (both
    private drafts and published stories), newest first.

    Headers:
        Authorization: Bearer <access_token>

    Optional query params:
        ?visibility=private | public   (filter by visibility)
    """

    authentication_classes = []
    permission_classes = []

    def get(self, request: Request) -> Response:
        user, err = _require_auth(request)
        if err:
            return err

        qs = SavedStory.objects.filter(author=user).select_related("author")

        visibility = request.query_params.get("visibility")
        if visibility == "public":
            qs = qs.filter(is_public=True)
        elif visibility == "private":
            qs = qs.filter(is_public=False)

        return Response(
            {"stories": StoryDetailSerializer(qs, many=True).data},
            status=status.HTTP_200_OK,
        )


# ---------------------------------------------------------------------------
# 5. Like / Unlike Story  —  POST /api/library/<story_id>/like
# ---------------------------------------------------------------------------

class LikeStoryView(APIView):
    """
    POST /api/library/<story_id>/like

    Toggle like on a public story.
    - If the user has not liked it  → like it   (201)
    - If the user has already liked → unlike it (200)

    Only public stories can be liked.

    Headers:
        Authorization: Bearer <access_token>

    Response:
        { "liked": true | false, "like_count": <int> }
    """

    authentication_classes = []
    permission_classes = []

    def post(self, request: Request, story_id: int) -> Response:
        user, err = _require_auth(request)
        if err:
            return err

        story, err = _get_story_or_404(story_id)
        if err:
            return err

        if not story.is_public:
            return Response(
                {"error": "You can only like public stories."},
                status=status.HTTP_400_BAD_REQUEST,
            )

        try:
            StoryLike.objects.create(user=user, story=story)
            liked = True
            response_status = status.HTTP_201_CREATED
        except IntegrityError:
            # Already liked — toggle off
            StoryLike.objects.filter(user=user, story=story).delete()
            liked = False
            response_status = status.HTTP_200_OK

        return Response(
            {"liked": liked, "like_count": story.likes.count()},
            status=response_status,
        )


# ---------------------------------------------------------------------------
# 6 & 7. Comments  —  POST & GET /api/library/<story_id>/comments
# ---------------------------------------------------------------------------

class StoryCommentsView(APIView):
    """
    GET  /api/library/<story_id>/comments   → list all comments (public stories only)
    POST /api/library/<story_id>/comments   → add a comment (auth required)

    GET is open if the story is public.
    POST requires Authorization: Bearer <access_token>.
    """

    authentication_classes = []
    permission_classes = []

    # ── GET ──────────────────────────────────────────────────────────────────

    def get(self, request: Request, story_id: int) -> Response:
        story, err = _get_story_or_404(story_id)
        if err:
            return err

        # Authenticated users can see comments on their own private stories too
        user = get_user_from_request(request)
        if not story.is_public:
            if user is None or story.author_id != user.pk:
                return Response(
                    {"error": "This story is private."},
                    status=status.HTTP_403_FORBIDDEN,
                )

        comments = story.comments.select_related("author").all()
        return Response(
            {
                "story_id":      story.pk,
                "comment_count": comments.count(),
                "comments":      CommentSerializer(comments, many=True).data,
            },
            status=status.HTTP_200_OK,
        )

    # ── POST ─────────────────────────────────────────────────────────────────

    def post(self, request: Request, story_id: int) -> Response:
        user, err = _require_auth(request)
        if err:
            return err

        story, err = _get_story_or_404(story_id)
        if err:
            return err

        if not story.is_public:
            return Response(
                {"error": "Comments can only be added to public stories."},
                status=status.HTTP_400_BAD_REQUEST,
            )

        serializer = AddCommentRequestSerializer(data=request.data)
        if not serializer.is_valid():
            return Response(
                {"error": "Invalid data.", "detail": serializer.errors},
                status=status.HTTP_400_BAD_REQUEST,
            )

        comment = StoryComment.objects.create(
            author=user,
            story=story,
            content=serializer.validated_data["content"],
        )

        logger.info("User %s commented on story #%d", user.email, story.pk)
        return Response(
            {"message": "Comment added.", "comment": CommentSerializer(comment).data},
            status=status.HTTP_201_CREATED,
        )


# ---------------------------------------------------------------------------
# 8. Get Single Story Detail  —  GET /api/library/<story_id>
# ---------------------------------------------------------------------------

class StoryDetailView(APIView):
    """
    GET /api/library/<story_id>

    Returns a single story with full content.
    Open if public; private stories are visible only to their author.
    """

    authentication_classes = []
    permission_classes = []

    def get(self, request: Request, story_id: int) -> Response:
        story, err = _get_story_or_404(story_id)
        if err:
            return err

        if not story.is_public:
            user = get_user_from_request(request)
            if user is None or story.author_id != user.pk:
                return Response(
                    {"error": "This story is private."},
                    status=status.HTTP_403_FORBIDDEN,
                )

        return Response(
            {"story": StoryDetailSerializer(story).data},
            status=status.HTTP_200_OK,
        )
