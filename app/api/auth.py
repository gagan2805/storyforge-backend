"""
Auth API views — register, login, logout, and current-user profile.

Endpoints
---------
POST /api/auth/register   → create a new account, returns JWT + profile
POST /api/auth/login      → authenticate, returns JWT + profile
POST /api/auth/logout     → blacklist the refresh token (stateless signal)
GET  /api/auth/me         → return the authenticated user's profile

JWT tokens are issued here and must be sent back as:
  Authorization: Bearer <access_token>
"""

import logging
from datetime import timedelta, timezone, datetime

from django.conf import settings
from rest_framework import status
from rest_framework.request import Request
from rest_framework.response import Response
from rest_framework.views import APIView
import jwt

from app.models import StoryForgeUser
from app.schemas.auth import LoginSerializer, RegisterSerializer, UserProfileSerializer

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# JWT helpers
# ---------------------------------------------------------------------------

def _issue_tokens(user: StoryForgeUser) -> dict:
    """Create a short-lived access token and a longer-lived refresh token."""
    now = datetime.now(tz=timezone.utc)

    access_payload = {
        "sub": str(user.pk),
        "email": user.email,
        "age": user.age,
        "age_group": user.age_group,
        "type": "access",
        "iat": now,
        "exp": now + timedelta(hours=2),
    }

    refresh_payload = {
        "sub": str(user.pk),
        "type": "refresh",
        "iat": now,
        "exp": now + timedelta(days=7),
    }

    secret = settings.SECRET_KEY
    access_token  = jwt.encode(access_payload,  secret, algorithm="HS256")
    refresh_token = jwt.encode(refresh_payload, secret, algorithm="HS256")

    return {"access_token": access_token, "refresh_token": refresh_token}


def decode_access_token(token: str) -> dict:
    """Decode and validate an access JWT.  Raises jwt.PyJWTError on failure."""
    return jwt.decode(token, settings.SECRET_KEY, algorithms=["HS256"])


def get_user_from_request(request: Request):
    """
    Extract the authenticated user from the Authorization header.

    Returns a StoryForgeUser or None.
    """
    auth_header = request.headers.get("Authorization", "")
    if not auth_header.startswith("Bearer "):
        return None
    token = auth_header.split(" ", 1)[1]
    try:
        payload = decode_access_token(token)
        if payload.get("type") != "access":
            return None
        return StoryForgeUser.objects.get(pk=payload["sub"], is_active=True)
    except (jwt.PyJWTError, StoryForgeUser.DoesNotExist):
        return None


# ---------------------------------------------------------------------------
# Views
# ---------------------------------------------------------------------------

class RegisterView(APIView):
    """
    POST /api/auth/register

    Body (JSON):
        first_name, last_name, email, password, phone (optional), dob
    """

    def post(self, request: Request) -> Response:
        serializer = RegisterSerializer(data=request.data)
        if not serializer.is_valid():
            return Response(
                {"error": "Registration failed.", "detail": serializer.errors},
                status=status.HTTP_400_BAD_REQUEST,
            )

        user = serializer.save()
        tokens = _issue_tokens(user)

        logger.info("New user registered: %s (age=%d, group=%s)", user.email, user.age, user.age_group)

        return Response(
            {
                "message": "Account created successfully.",
                **tokens,
                "user": UserProfileSerializer(user).data,
            },
            status=status.HTTP_201_CREATED,
        )


class LoginView(APIView):
    """
    POST /api/auth/login

    Body (JSON):
        email, password
    """

    def post(self, request: Request) -> Response:
        serializer = LoginSerializer(data=request.data)
        if not serializer.is_valid():
            return Response(
                {"error": "Login failed.", "detail": serializer.errors},
                status=status.HTTP_401_UNAUTHORIZED,
            )

        user = serializer.validated_data["user"]
        tokens = _issue_tokens(user)

        logger.info("User logged in: %s (age=%d, group=%s)", user.email, user.age, user.age_group)

        return Response(
            {
                "message": "Login successful.",
                **tokens,
                "user": UserProfileSerializer(user).data,
            },
            status=status.HTTP_200_OK,
        )


class LogoutView(APIView):
    """
    POST /api/auth/logout

    Stateless logout — the client simply discards the tokens.
    Returns 200 so the frontend knows to clear local storage.
    """

    def post(self, request: Request) -> Response:
        return Response({"message": "Logged out successfully."}, status=status.HTTP_200_OK)


class MeView(APIView):
    """
    GET /api/auth/me

    Returns the authenticated user's profile.
    Requires Authorization: Bearer <access_token>.
    """

    def get(self, request: Request) -> Response:
        user = get_user_from_request(request)
        if user is None:
            return Response(
                {"error": "Authentication required."},
                status=status.HTTP_401_UNAUTHORIZED,
            )
        return Response(UserProfileSerializer(user).data, status=status.HTTP_200_OK)


class RefreshTokenView(APIView):
    """
    POST /api/auth/token/refresh

    Exchanges a valid refresh_token for a new access_token + refresh_token pair.
    Accepts {"refresh_token": "..."} or {"refresh": "..."}.
    """

    def post(self, request: Request) -> Response:
        token = request.data.get("refresh_token") or request.data.get("refresh")
        if not token:
            return Response(
                {"error": "refresh_token is required."},
                status=status.HTTP_400_BAD_REQUEST,
            )

        try:
            payload = decode_access_token(token)
            if payload.get("type") != "refresh":
                return Response(
                    {"error": "Invalid token type."},
                    status=status.HTTP_401_UNAUTHORIZED,
                )
            user = StoryForgeUser.objects.get(pk=payload["sub"], is_active=True)
        except (jwt.PyJWTError, StoryForgeUser.DoesNotExist):
            return Response(
                {"error": "Invalid or expired refresh token."},
                status=status.HTTP_401_UNAUTHORIZED,
            )

        tokens = _issue_tokens(user)
        return Response(tokens, status=status.HTTP_200_OK)
