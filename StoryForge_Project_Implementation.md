# StoryForge Project — Implementation Summary for Presentation

**Prepared for:** Project presentation / PowerPoint preparation  
**Project:** StoryForge — A Lightweight SLM-Based Interactive Story Generation System  
**Repository area:** Backend implementation

---

## 1. Executive Summary

StoryForge is an AI-assisted interactive story-generation platform implemented with a Django REST API and a custom small language model (SLM). The system combines:

- A locally hosted, decoder-only Transformer model for story drafting
- Google Gemini for post-processing, grammar, flow, age-appropriate content, and next-choice suggestions
- JWT-based user authentication
- A SQLite-backed story library
- Public/private story publication, likes, and comments
- Interactive chapter continuation
- Configurable generation controls such as length, temperature, and top-k sampling

The backend already contains the core application flow from account creation through story generation, continuation, saving, publishing, and community interaction.

---

## 2. Project Objectives Implemented

1. Build a custom lightweight language model for story generation.
2. Train or fine-tune a Transformer/SLM using story text data.
3. Expose the model through a REST backend.
4. Generate stories from genre, character, setting, and tone.
5. Allow users to customize generation using prompts and sampling settings.
6. Continue stories chapter by chapter with user-selected directions.
7. Improve generated text using Gemini post-processing.
8. Apply DOB-based age and content categories.
9. Authenticate users and issue JWT access/refresh tokens.
10. Provide private and public story libraries.
11. Support publishing, likes, comments, filtering, and pagination.
12. Provide model health and readiness reporting.

---

## 3. System Architecture

```text
Frontend / API Client
          |
          v
Django REST API Views
          |
          +-- Authentication service
          +-- Story generation service
          +-- Continuation service
          +-- Story library service
          |
          v
SLM Pipeline                         Gemini Pipeline
GPT inference + prompt building      Grammar and flow refinement
 + top-k / temperature tuning        Age-appropriate editing
 + story continuation context        JSON next-choice suggestions
          |
          v
PyTorch checkpoint
checkpoints/best_model_params.pt
          |
          v
SQLite database
Users, saved stories, likes, comments
```

---

## 4. Custom SLM / Transformer Implementation

### 4.1 Model architecture

The project includes a nanoGPT-style decoder-only Transformer implemented in PyTorch.

Main components:

- Token embeddings
- Learned positional embeddings
- Causal multi-head self-attention
- Transformer decoder blocks
- Feed-forward MLP blocks
- Layer normalization
- GELU activation
- Residual connections
- Language-model output head
- Tied token embedding and output weights
- Flash Attention support through `scaled_dot_product_attention` when available

### 4.2 Model configuration

The inference configuration currently defaults to:

| Parameter | Default |
|---|---:|
| Context length | 128 |
| Vocabulary size | 50,257 |
| Transformer layers | 6 |
| Attention heads | 6 |
| Embedding dimension | 384 |
| Dropout during inference | 0.0 |

The standalone training script provides an improved configurable default:

| Parameter | Training default |
|---|---:|
| Context length | 256 |
| Transformer layers | 8 |
| Attention heads | 8 |
| Embedding dimension | 512 |
| Dropout | 0.1 |

**Important presentation note:** the runtime architecture must match the saved checkpoint. Training dimensions are configurable through CLI arguments and environment variables.

### 4.3 Checkpoint and startup behavior

- A trained checkpoint exists at `checkpoints/best_model_params.pt` and is approximately 114 MB.
- The model and tokenizer are loaded once during Django startup.
- The server avoids reloading the model for every API request.
- A missing or incompatible checkpoint is handled gracefully.
- The server can start without a checkpoint, but generation responds with an appropriate service-unavailable error.
- Evaluation mode disables dropout during inference.

---

## 5. Training Pipeline

The project includes both Colab/notebook workflows and a standalone training script.

Implemented training features:

- Raw `.txt` story corpus loading
- Directory-of-files or single-file data input
- GPT-2 `tiktoken` tokenization
- 95%/5% train-validation split
- Random context-batch sampling
- Next-token language-model loss
- AdamW optimizer
- Weight decay
- Cosine learning-rate decay
- Linear learning-rate warmup
- Gradient accumulation
- Gradient clipping
- CUDA mixed-precision support
- Periodic validation-loss evaluation
- Best validation checkpoint saving
- Latest checkpoint saving for resume
- Periodic story-quality samples
- Resume-from-checkpoint support
- CPU, CUDA, MPS, and automatic-device support

Default training settings include:

- 5,000 iterations
- Batch size 32
- Gradient accumulation 4
- Effective batch size 128
- Learning rate 3×10⁻⁴
- Weight decay 0.1
- Warmup 200 iterations
- Validation every 250 iterations
- Sampling every 500 iterations

---

## 6. Story Generation Pipeline

The story-generation flow is:

1. Validate request fields.
2. Derive age category from DOB when the user is authenticated.
3. Build a prompt from genre, character, setting, and tone.
4. Accept an optional custom prompt that replaces the structured prompt.
5. Tokenize the prompt using GPT-2 `tiktoken`.
6. Generate new tokens using temperature and top-k sampling.
7. Clamp context to the model's configured block size.
8. Decode model output.
9. Remove the prompt prefix.
10. Trim output to the final complete sentence.
11. Generate a heuristic title.
12. Send the draft to Gemini for refinement.
13. Return the final title and story.

Generation length mappings:

| Length | Target |
|---|---|
| Short | Approximately 100 words / 150 tokens |
| Medium | Approximately 300 words / 400 tokens |
| Long | Approximately 500 words / 700 tokens |

Generation controls:

- Temperature range: 0.1–2.0
- Top-k range: 0–500
- Top-k 0 disables filtering
- Custom prompt support

---

## 7. Gemini AI Refinement

Gemini is integrated as a lightweight post-processing editor.

Implemented behavior:

- Grammar and spelling correction
- Punctuation repair
- Sentence-flow improvement
- Paragraph organization
- Narrative inconsistency checks
- Preservation of plot, characters, and core meaning
- Approximate preservation of story length
- Cached Gemini model/client reuse
- Graceful fallback to raw SLM output if Gemini is unavailable
- API-key and network-error handling

Gemini model name used in the implementation: `gemini-3.5-flash-lite`.

### Age-appropriate content

Age categories are derived from the authenticated user's DOB:

| Age | Category | Content policy |
|---|---|---|
| Under 13 | Children | Safe, friendly, no violence, romance, or adult themes |
| 13–17 | Teen | Mild adventure/drama; no graphic violence or explicit content |
| 18–24 | Young Adult | Moderate romance/conflict; no graphic or explicit content |
| 25+ | Adult | Mature creative-writing themes within platform norms |

Anonymous requests currently default to the adult category.

---

## 8. Interactive Story Continuation

The backend implements a dedicated multi-chapter continuation endpoint.

Continuation features:

- Accepts the full story accumulated so far
- Accepts a chapter number and user-selected direction
- Uses the recent story context for continuity
- Builds an SLM continuation prompt
- Generates a new chapter draft
- Uses one combined Gemini API call to:
  - Refine the chapter
  - Generate two next-step story suggestions
- Returns a chapter title
- Returns only the new chapter text
- Returns the complete accumulated story
- Returns two suggestion chips for the next decision
- Falls back to raw chapter text and generic suggestions on Gemini failure

---

## 9. Authentication and JWT Security

### Implemented account features

- Custom Django user model
- Email as the unique login identifier
- Registration with first name, last name, email, password, phone, and DOB
- Password hashing through Django authentication
- Email uniqueness validation
- DOB validation
- Password minimum length of eight characters
- Email/password login
- User profile endpoint
- Logout response for client-side token removal
- Refresh-token exchange

### JWT behavior

- HS256 signing
- Access token lifetime: 2 hours
- Refresh token lifetime: 7 days
- Access tokens contain user ID, email, age, and age group
- Refresh tokens contain user ID and token type
- Bearer token authentication via `Authorization: Bearer <token>`
- Invalid, expired, and wrong-token-type handling

---

## 10. Story Library and Community Features

### Implemented data models

**StoryForgeUser**

- First name
- Last name
- Email
- Phone
- Date of birth
- Active/staff flags
- Creation timestamp
- Derived age and age category

**SavedStory**

- Author
- Title
- Full content
- Genre
- Character
- Setting
- Tone
- Private/public visibility
- Published timestamp
- Creation/update timestamps
- Like count
- Comment count

**StoryLike**

- User
- Story
- Unique user/story combination
- Creation timestamp

**StoryComment**

- Author
- Story
- Comment content
- Creation/update timestamps

### Implemented library operations

- Save a generated story as a private draft
- Toggle publish/unpublish status
- View all public stories
- Filter public stories by genre
- Paginate public stories
- View the authenticated user's private and public stories
- Filter personal stories by visibility
- View public or authorized private story details
- Like or unlike public stories
- Add comments to public stories
- List comments on public stories
- Prevent comments or likes on private stories
- Restrict publishing and modifications to the story owner

---

## 11. REST API Surface

| Method | Endpoint | Purpose | Authentication |
|---|---|---|---|
| GET | `/health` | Model/server health | Public |
| POST | `/api/auth/register` | Create account | Public |
| POST | `/api/auth/login` | Login and receive JWT pair | Public |
| POST | `/api/auth/logout` | Logout response | Public |
| GET | `/api/auth/me` | Current user profile | JWT |
| POST | `/api/auth/token/refresh` | Refresh JWT pair | Refresh token |
| GET | `/api/stories/generate` | Generation options and examples | Public |
| POST | `/api/stories/generate` | Generate first story | Optional JWT |
| POST | `/api/stories/continue` | Generate next chapter | Optional JWT |
| POST | `/api/library/save` | Save private story | JWT |
| GET | `/api/library/public` | Public story feed | Public |
| GET | `/api/library/my` | Current user's library | JWT |
| GET | `/api/library/<id>` | Story detail | Public/private rules |
| POST | `/api/library/<id>/publish` | Toggle publication | JWT + owner |
| POST | `/api/library/<id>/like` | Toggle like | JWT |
| GET | `/api/library/<id>/comments` | List comments | Public/private rules |
| POST | `/api/library/<id>/comments` | Add comment | JWT |

---

## 12. Validation and Error Handling

Implemented validation and response handling includes:

- Required story fields
- Length choice validation
- Temperature range validation
- Top-k range validation
- Chapter number minimum validation
- Custom-prompt support
- Invalid registration data
- Duplicate email checks
- Invalid login credentials
- Invalid or missing JWT handling
- Model-not-loaded handling with HTTP 503
- Internal-generation errors with HTTP 500
- Story ownership checks
- Private-story authorization checks
- Public-story-only likes and comments
- JSON request parsing
- Gemini failure fallback

---

## 13. Database and Persistence

- Django ORM
- SQLite database for development and persistence
- Custom user migration
- Saved-story migration
- Story-like migration
- Story-comment migration
- Unique database constraint preventing duplicate likes
- Cascade deletion for user-owned stories, likes, and comments

The database file `db.sqlite3` is present in the project.

---

## 14. Configuration and Deployment Readiness

Implemented configuration features:

- `.env` loading using `python-dotenv`
- Configurable checkpoint path
- Configurable compute device
- Configurable model dimensions
- Configurable default generation parameters
- Configurable Django secret key
- Configurable debug mode
- Configurable allowed hosts
- Configurable CORS origins
- CORS support for a Next.js frontend
- Gunicorn dependency for production serving
- Convenience development server script
- Logging configuration
- Model startup error handling

---

## 15. Testing Implemented

The project includes Django/DRF test coverage for:

### Health endpoint

- Healthy-model response
- Degraded/missing-model response
- Endpoint list in health payload

### Story generation endpoint

- Valid story-generation request
- Custom prompt forwarding
- Short, medium, and long lengths
- Default medium length
- Missing required fields
- Invalid length
- Model-not-loaded 503
- Unexpected error 500

Tests mock the story service and model responses, allowing API behavior to be validated without requiring live generation.

---

## 16. Repository and Notebook Deliverables

The project includes:

- Core Django backend source
- API, schema, service, model, and ML layers
- Django migrations
- Unit and endpoint tests
- Standalone training script
- Google Colab training notebook
- SLM notebook and exported HTML
- Trained model checkpoint
- SQLite database
- Requirements manifest
- Development server entry point
- README documentation

This indicates that the work spans model experimentation, backend engineering, API integration, and deployment preparation.

---

## 17. Recommended PowerPoint Slide Structure

1. **Title:** StoryForge — Lightweight SLM-Based Interactive Story Generation
2. **Problem and Motivation:** Personalized, age-safe, interactive story creation
3. **Project Objectives:** Generation, continuation, personalization, community library
4. **End-to-End System Architecture:** Frontend → API → SLM → Gemini → database
5. **SLM Overview:** NanoGPT-style decoder-only Transformer
6. **Model Architecture:** Embeddings, attention heads, blocks, MLP, decoder output
7. **Training Pipeline:** Data → tokenization → training → validation → checkpoint
8. **Training Configuration:** Layers, heads, dimension, context size, batch size, optimizer
9. **Story Generation Workflow:** Structured prompt to refined story
10. **Gemini Post-Processing:** Grammar, readability, consistency, and age adaptation
11. **Interactive Continuation:** Previous story + selected choice → next chapter
12. **Age-Gating Feature:** DOB to content category
13. **Authentication:** Registration, login, JWT, refresh, logout
14. **Story Library:** Save, publish, private/public, details
15. **Social Features:** Likes and comments
16. **REST API Design:** Endpoint and method overview
17. **Database Schema:** User, SavedStory, StoryLike, StoryComment
18. **Health and Error Handling:** 200/400/401/403/500/503 behavior
19. **Testing and Validation:** Health and generation test coverage
20. **Implemented vs. Future Work:** Honest project status
21. **Results and Demo Flow:** Registration → generate → continue → save → publish
22. **Challenges and Solutions:** Incomplete model output, context limits, fallback behavior
23. **Future Enhancements:** Frontend, PostgreSQL, streaming, Docker, queueing, observability
24. **Conclusion:** Core platform and technical contributions

---

## 18. Key Demo Script

1. Register a user with DOB.
2. Log in and receive access/refresh tokens.
3. Call `GET /api/stories/generate` to retrieve supported options.
4. Generate a fantasy story with a selected character, setting, and tone.
5. Demonstrate Gemini-refined output and title generation.
6. Choose a continuation direction.
7. Generate chapter two and display suggested next choices.
8. Save the story to the private library.
9. Publish the story publicly.
10. Like the story and add a comment.
11. Retrieve public and personal story lists.
12. Call `/health` to show model readiness.

---

## 19. Results and Contributions to Emphasize

- Implemented a complete custom Transformer inference backend, not only an external API wrapper.
- Integrated two AI components: local SLM generation and cloud Gemini refinement.
- Implemented real model lifecycle management and checkpoint loading.
- Added context-aware interactive continuation rather than independent story generation.
- Added user-specific age gating derived from DOB.
- Built a full story-library backend with authorization and social features.
- Designed a clear separation of API, serializers, services, ML, and database layers.
- Included fallback behavior for unavailable model or Gemini services.
- Included tests and deploy-oriented configuration.

---

## 20. Current Limitations / Future Work

- The frontend is not included in this backend repository.
- SQLite is appropriate for development but PostgreSQL would be recommended for production.
- JWT logout is currently stateless; there is no server-side refresh-token revocation list.
- There is no streaming story-generation response.
- Long or concurrent generation requests do not use a background task queue.
- Deployment containerization and CI/CD are not yet represented by project files.
- The README should be synchronized with the expanded authentication/library/continuation implementation.
- Runtime model dimensions and training dimensions must be kept consistent with the checkpoint.
- Database-backed search and ranking could be added for public story discovery.

---

## 21. One-Line Project Summary

**StoryForge is a Django REST backend that combines a custom nanoGPT-style small language model, Gemini refinement, age-aware interactive continuation, JWT authentication, and a private/public story community library.**
