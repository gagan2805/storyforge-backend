"""
StoryForge models.

Models
------
StoryForgeUser  — custom user (email login, DOB for age-gating)
SavedStory      — a story saved to a user account (private or public)
StoryLike       — a user's like on a public story (unique per user+story)
StoryComment    — a comment left on a public story
"""

from datetime import date

from django.contrib.auth.models import (
    AbstractBaseUser,
    BaseUserManager,
    PermissionsMixin,
)
from django.db import models


class StoryForgeUserManager(BaseUserManager):
    """Custom manager that uses email as the unique identifier."""

    def create_user(self, email: str, password: str = None, **extra_fields):
        if not email:
            raise ValueError("Email is required.")
        email = self.normalize_email(email)
        user = self.model(email=email, **extra_fields)
        user.set_password(password)
        user.save(using=self._db)
        return user

    def create_superuser(self, email: str, password: str, **extra_fields):
        extra_fields.setdefault("is_staff", True)
        extra_fields.setdefault("is_superuser", True)
        return self.create_user(email, password, **extra_fields)


class StoryForgeUser(AbstractBaseUser, PermissionsMixin):
    """
    Custom user model for StoryForge.

    Fields
    ------
    first_name  : str
    last_name   : str
    email       : str  (unique, used as login identifier)
    phone       : str  (optional)
    dob         : date (date of birth — used to compute age)
    """

    first_name = models.CharField(max_length=100)
    last_name = models.CharField(max_length=100)
    email = models.EmailField(unique=True)
    phone = models.CharField(max_length=20, blank=True, default="")
    dob = models.DateField(help_text="Date of birth (YYYY-MM-DD)")

    is_active = models.BooleanField(default=True)
    is_staff = models.BooleanField(default=False)
    created_at = models.DateTimeField(auto_now_add=True)

    objects = StoryForgeUserManager()

    USERNAME_FIELD = "email"
    REQUIRED_FIELDS = ["first_name", "last_name", "dob"]

    class Meta:
        db_table = "storyforge_user"
        verbose_name = "User"

    def __str__(self):
        return f"{self.first_name} {self.last_name} <{self.email}>"

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    @property
    def age(self) -> int:
        """Return the user's current age in whole years."""
        today = date.today()
        birthday_this_year = self.dob.replace(year=today.year)
        extra = 1 if birthday_this_year > today else 0
        return today.year - self.dob.year - extra

    @property
    def age_group(self) -> str:
        """
        Map age to a content rating category used by the story generator.

        Returns one of: "children" | "teen" | "young_adult" | "adult"
        """
        age = self.age
        if age < 13:
            return "children"
        elif age < 18:
            return "teen"
        elif age < 25:
            return "young_adult"
        else:
            return "adult"


# ---------------------------------------------------------------------------
# SavedStory
# ---------------------------------------------------------------------------

class SavedStory(models.Model):
    """
    A story saved to a user's account.

    Visibility
    ----------
    is_public=False  → private draft (only the author can see it)
    is_public=True   → published (visible in the public feed)
    """

    VISIBILITY_PRIVATE = "private"
    VISIBILITY_PUBLIC  = "public"

    author = models.ForeignKey(
        StoryForgeUser,
        on_delete=models.CASCADE,
        related_name="stories",
    )
    title   = models.CharField(max_length=300)
    content = models.TextField()

    # Story metadata stored for display / filtering
    genre     = models.CharField(max_length=100, blank=True, default="")
    character = models.CharField(max_length=100, blank=True, default="")
    setting   = models.CharField(max_length=200, blank=True, default="")
    tone      = models.CharField(max_length=100, blank=True, default="")

    is_public    = models.BooleanField(default=False)
    published_at = models.DateTimeField(null=True, blank=True)

    created_at = models.DateTimeField(auto_now_add=True)
    updated_at = models.DateTimeField(auto_now=True)

    class Meta:
        db_table = "storyforge_saved_story"
        ordering = ["-created_at"]
        verbose_name = "Saved Story"

    def __str__(self):
        vis = "public" if self.is_public else "private"
        return f"[{vis}] {self.title} by {self.author.email}"

    @property
    def like_count(self) -> int:
        return self.likes.count()

    @property
    def comment_count(self) -> int:
        return self.comments.count()


# ---------------------------------------------------------------------------
# StoryLike
# ---------------------------------------------------------------------------

class StoryLike(models.Model):
    """
    A single like by one user on one public story.
    Unique constraint prevents double-liking.
    """

    user  = models.ForeignKey(
        StoryForgeUser,
        on_delete=models.CASCADE,
        related_name="likes",
    )
    story = models.ForeignKey(
        SavedStory,
        on_delete=models.CASCADE,
        related_name="likes",
    )
    created_at = models.DateTimeField(auto_now_add=True)

    class Meta:
        db_table = "storyforge_story_like"
        unique_together = ("user", "story")
        verbose_name = "Story Like"

    def __str__(self):
        return f"{self.user.email} ♥ {self.story.title}"


# ---------------------------------------------------------------------------
# StoryComment
# ---------------------------------------------------------------------------

class StoryComment(models.Model):
    """
    A comment left on a publicly published story.
    """

    author  = models.ForeignKey(
        StoryForgeUser,
        on_delete=models.CASCADE,
        related_name="comments",
    )
    story   = models.ForeignKey(
        SavedStory,
        on_delete=models.CASCADE,
        related_name="comments",
    )
    content    = models.TextField(max_length=2000)
    created_at = models.DateTimeField(auto_now_add=True)
    updated_at = models.DateTimeField(auto_now=True)

    class Meta:
        db_table = "storyforge_story_comment"
        ordering = ["created_at"]
        verbose_name = "Story Comment"

    def __str__(self):
        return f"{self.author.email} on '{self.story.title}'"
