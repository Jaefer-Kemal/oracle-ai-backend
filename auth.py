"""Tokens, passwords and roles.

Roles:
  admin  - full access to the dashboard
  viewer - read-only access, used for the public demo
"""
from datetime import datetime, timedelta, timezone
from typing import Optional

import bcrypt
from fastapi import Depends, HTTPException, status
from fastapi.security import OAuth2PasswordBearer
from jose import JWTError, jwt

import config

ALGORITHM = "HS256"
oauth2_scheme = OAuth2PasswordBearer(tokenUrl="auth/login", auto_error=False)


class CurrentUser:
    def __init__(self, username: str, role: str) -> None:
        self.username = username
        self.role = role

    @property
    def is_admin(self) -> bool:
        return self.role == "admin"

    @property
    def is_demo(self) -> bool:
        return self.role == "viewer"


def get_password_hash(password: str) -> str:
    return bcrypt.hashpw(password.encode("utf-8"), bcrypt.gensalt()).decode("utf-8")


def verify_password(plain: str, hashed: str) -> bool:
    try:
        return bcrypt.checkpw(plain.encode("utf-8"), hashed.encode("utf-8"))
    except (ValueError, TypeError):
        return False


def _encode(data: dict, secret: str, expires: timedelta, kind: str) -> str:
    payload = dict(data)
    payload.update({"exp": datetime.now(timezone.utc) + expires, "type": kind})
    return jwt.encode(payload, secret, algorithm=ALGORITHM)


def create_access_token(username: str, role: str, minutes: Optional[int] = None) -> str:
    return _encode(
        {"sub": username, "role": role},
        config.JWT_SECRET,
        timedelta(minutes=minutes or config.ACCESS_TOKEN_MINUTES),
        "access",
    )


def create_refresh_token(username: str, role: str) -> str:
    return _encode(
        {"sub": username, "role": role},
        config.JWT_REFRESH_SECRET,
        timedelta(days=config.REFRESH_TOKEN_DAYS),
        "refresh",
    )


def _decode(token: str, secret: str, kind: str) -> Optional[dict]:
    try:
        payload = jwt.decode(token, secret, algorithms=[ALGORITHM])
    except JWTError:
        return None
    if payload.get("type") != kind or not payload.get("sub"):
        return None
    return payload


def decode_access_token(token: str) -> Optional[dict]:
    return _decode(token, config.JWT_SECRET, "access")


def decode_refresh_token(token: str) -> Optional[dict]:
    return _decode(token, config.JWT_REFRESH_SECRET, "refresh")


def get_current_user(token: Optional[str] = Depends(oauth2_scheme)) -> CurrentUser:
    payload = decode_access_token(token) if token else None
    if not payload:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Sign in to continue.",
            headers={"WWW-Authenticate": "Bearer"},
        )
    return CurrentUser(payload["sub"], payload.get("role", "viewer"))


def get_optional_user(token: Optional[str] = Depends(oauth2_scheme)) -> Optional[CurrentUser]:
    payload = decode_access_token(token) if token else None
    return CurrentUser(payload["sub"], payload.get("role", "viewer")) if payload else None


def require_admin(user: CurrentUser = Depends(get_current_user)) -> CurrentUser:
    if not user.is_admin:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="This is a read-only demo. Changes are turned off.",
        )
    return user
