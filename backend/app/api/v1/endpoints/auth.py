"""Authentication, token rotation, password reset & profile endpoints."""

from __future__ import annotations

import secrets
from datetime import datetime, timedelta, timezone
from typing import Any

from fastapi import APIRouter, Depends, HTTPException, Request, status
from pydantic import BaseModel, Field

from backend.app.core.security import (
    auth_rate_limiter,
    create_jwt_token,
    decode_jwt_token,
    get_current_user,
    hash_password,
    sha256_hex,
    verify_password,
)
from backend.app.core.cache import cache_invalidate_prefix
from backend.app.db.database import execute, fetch_one

router = APIRouter(prefix="/auth", tags=["Authentication"])


class RegisterRequest(BaseModel):
    email: str = Field(..., min_length=5, max_length=255)
    full_name: str = Field(..., min_length=2, max_length=150)
    password: str = Field(..., min_length=8, max_length=128)


class LoginRequest(BaseModel):
    email: str
    password: str


class RefreshRequest(BaseModel):
    refresh_token: str


class ForgotPasswordRequest(BaseModel):
    email: str


class ResetPasswordRequest(BaseModel):
    reset_token: str
    new_password: str = Field(..., min_length=8, max_length=128)


class UpdateProfileRequest(BaseModel):
    full_name: str | None = Field(default=None, min_length=2, max_length=150)
    theme_preference: str | None = Field(default=None, pattern="^(light|dark|system)$")


def _issue_session_tokens(user: dict[str, Any]) -> dict[str, Any]:
    access_token, access_exp = create_jwt_token(str(user["id"]), user["role"], token_type="access")
    refresh_token, refresh_exp = create_jwt_token(str(user["id"]), user["role"], token_type="refresh")
    exp_iso = datetime.fromtimestamp(refresh_exp, tz=timezone.utc).isoformat()
    execute(
        "INSERT INTO refresh_tokens (user_id, token_hash, expires_at) VALUES (?, ?, ?)",
        (user["id"], sha256_hex(refresh_token), exp_iso),
    )
    safe_user = {
        "id": user["id"],
        "email": user["email"],
        "full_name": user["full_name"],
        "role": user["role"],
        "theme_preference": user.get("theme_preference", "dark"),
    }
    return {
        "access_token": access_token,
        "refresh_token": refresh_token,
        "token_type": "bearer",
        "expires_at": access_exp,
        "user": safe_user,
    }


@router.post("/register", status_code=status.HTTP_201_CREATED)
def register(payload: RegisterRequest, request: Request) -> dict[str, Any]:
    auth_rate_limiter.check(request.client.host if request.client else "unknown")
    email = payload.email.strip().lower()
    if "@" not in email or "." not in email.split("@")[-1]:
        raise HTTPException(status_code=400, detail="Please enter a valid email address.")
    if fetch_one("SELECT id FROM users WHERE email = ?", (email,)):
        raise HTTPException(status_code=409, detail="An account with this email already exists.")
    user_id = execute(
        "INSERT INTO users (email, full_name, password_hash, role) VALUES (?, ?, ?, 'analyst')",
        (email, payload.full_name.strip(), hash_password(payload.password)),
    )
    user = fetch_one("SELECT id, email, full_name, role, theme_preference FROM users WHERE id = ?", (user_id,))
    return _issue_session_tokens(user)  # type: ignore[arg-type]


@router.post("/login")
def login(payload: LoginRequest, request: Request) -> dict[str, Any]:
    auth_rate_limiter.check(request.client.host if request.client else "unknown")
    email = payload.email.strip().lower()
    user = fetch_one("SELECT * FROM users WHERE email = ?", (email,))
    if not user or not verify_password(payload.password, user["password_hash"]):
        raise HTTPException(status_code=401, detail="Invalid email or password.")
    if not user["is_active"]:
        raise HTTPException(status_code=403, detail="Account is deactivated.")
    execute("UPDATE users SET last_login_at = datetime('now') WHERE id = ?", (user["id"],))
    return _issue_session_tokens(user)


@router.post("/refresh")
def refresh(payload: RefreshRequest) -> dict[str, Any]:
    decoded = decode_jwt_token(payload.refresh_token, expected_type="refresh")
    tok_hash = sha256_hex(payload.refresh_token)
    stored = fetch_one("SELECT * FROM refresh_tokens WHERE token_hash = ? AND revoked_at IS NULL", (tok_hash,))
    if not stored:
        raise HTTPException(status_code=401, detail="Refresh token revoked or invalid.")
    # Rotate token cleanly
    execute("UPDATE refresh_tokens SET revoked_at = datetime('now') WHERE id = ?", (stored["id"],))
    user = fetch_one("SELECT id, email, full_name, role, theme_preference, is_active FROM users WHERE id = ?", (int(decoded["sub"]),))
    if not user or not user["is_active"]:
        raise HTTPException(status_code=401, detail="User not found.")
    return _issue_session_tokens(user)


@router.post("/logout")
def logout(payload: RefreshRequest) -> dict[str, str]:
    execute("UPDATE refresh_tokens SET revoked_at = datetime('now') WHERE token_hash = ?", (sha256_hex(payload.refresh_token),))
    return {"message": "Logged out successfully."}


@router.post("/forgot-password")
def forgot_password(payload: ForgotPasswordRequest) -> dict[str, Any]:
    user = fetch_one("SELECT id FROM users WHERE email = ?", (payload.email.strip().lower(),))
    demo_token = None
    if user:
        demo_token = secrets.token_urlsafe(24)
        exp = (datetime.now(timezone.utc) + timedelta(minutes=30)).isoformat()
        execute(
            "INSERT INTO password_reset_tokens (user_id, token_hash, expires_at) VALUES (?, ?, ?)",
            (user["id"], sha256_hex(demo_token), exp),
        )
    # In production, never return the token in HTTP body; send via email.
    return {
        "message": "If an account exists for that email, a password reset link has been issued.",
        "dev_reset_token": demo_token,
    }


@router.post("/reset-password")
def reset_password(payload: ResetPasswordRequest) -> dict[str, str]:
    tok = fetch_one(
        "SELECT * FROM password_reset_tokens WHERE token_hash = ? AND used_at IS NULL",
        (sha256_hex(payload.reset_token),),
    )
    if not tok:
        raise HTTPException(status_code=400, detail="Invalid or already-used reset token.")
    if datetime.fromisoformat(tok["expires_at"]) < datetime.now(timezone.utc):
        raise HTTPException(status_code=400, detail="Reset token has expired.")
    execute("UPDATE users SET password_hash = ? WHERE id = ?", (hash_password(payload.new_password), tok["user_id"]))
    execute("UPDATE password_reset_tokens SET used_at = datetime('now') WHERE id = ?", (tok["id"],))
    execute("UPDATE refresh_tokens SET revoked_at = datetime('now') WHERE user_id = ?", (tok["user_id"],))
    return {"message": "Password reset successfully. Please sign in with your new password."}


@router.get("/me")
def get_me(user: dict[str, Any] = Depends(get_current_user)) -> dict[str, Any]:
    return user


@router.patch("/me")
def update_me(payload: UpdateProfileRequest, user: dict[str, Any] = Depends(get_current_user)) -> dict[str, Any]:
    if payload.full_name is not None:
        execute("UPDATE users SET full_name = ?, updated_at = datetime('now') WHERE id = ?", (payload.full_name.strip(), user["id"]))
    if payload.theme_preference is not None:
        execute("UPDATE users SET theme_preference = ?, updated_at = datetime('now') WHERE id = ?", (payload.theme_preference, user["id"]))
    cache_invalidate_prefix(f"user:{user['id']}")
    return fetch_one(
        "SELECT id, email, full_name, role, theme_preference, avatar_url, created_at FROM users WHERE id = ?",
        (user["id"],),
    )  # type: ignore[return-value]
