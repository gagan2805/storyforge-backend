"""
Auth serializers for StoryForge.

Covers:
  • RegisterSerializer   — POST /api/auth/register
  • LoginSerializer      — POST /api/auth/login
  • UserProfileSerializer — GET  /api/auth/me
"""

from datetime import date

from rest_framework import serializers
from django.contrib.auth import authenticate

from app.models import StoryForgeUser


# ---------------------------------------------------------------------------
# Registration
# ---------------------------------------------------------------------------

class RegisterSerializer(serializers.Serializer):
    first_name = serializers.CharField(max_length=100)
    last_name  = serializers.CharField(max_length=100)
    email      = serializers.EmailField()
    password   = serializers.CharField(min_length=8, write_only=True)
    phone      = serializers.CharField(max_length=20, required=False, allow_blank=True, default="")
    dob        = serializers.DateField(
        help_text="Date of birth in YYYY-MM-DD format.",
    )

    def validate_email(self, value: str) -> str:
        if StoryForgeUser.objects.filter(email__iexact=value).exists():
            raise serializers.ValidationError("A user with this email already exists.")
        return value.lower()

    def validate_dob(self, value: date) -> date:
        if value >= date.today():
            raise serializers.ValidationError("Date of birth must be in the past.")
        age = (date.today() - value).days // 365
        if age > 120:
            raise serializers.ValidationError("Please enter a valid date of birth.")
        return value

    def create(self, validated_data: dict) -> StoryForgeUser:
        return StoryForgeUser.objects.create_user(
            email=validated_data["email"],
            password=validated_data["password"],
            first_name=validated_data["first_name"],
            last_name=validated_data["last_name"],
            phone=validated_data.get("phone", ""),
            dob=validated_data["dob"],
        )


# ---------------------------------------------------------------------------
# Login
# ---------------------------------------------------------------------------

class LoginSerializer(serializers.Serializer):
    email    = serializers.EmailField()
    password = serializers.CharField(write_only=True)

    def validate(self, attrs: dict) -> dict:
        email    = attrs.get("email", "").lower()
        password = attrs.get("password", "")

        user = authenticate(username=email, password=password)
        if user is None:
            raise serializers.ValidationError("Invalid email or password.")
        if not user.is_active:
            raise serializers.ValidationError("This account has been deactivated.")

        attrs["user"] = user
        return attrs


# ---------------------------------------------------------------------------
# Profile (read-only)
# ---------------------------------------------------------------------------

class UserProfileSerializer(serializers.ModelSerializer):
    age       = serializers.IntegerField(read_only=True)
    age_group = serializers.CharField(read_only=True)

    class Meta:
        model  = StoryForgeUser
        fields = [
            "id",
            "first_name",
            "last_name",
            "email",
            "phone",
            "dob",
            "age",
            "age_group",
            "created_at",
        ]
        read_only_fields = fields
