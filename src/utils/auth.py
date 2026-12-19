"""Authentification locale avec SQLite et mots de passe dérivés par scrypt."""

from __future__ import annotations

import hashlib
import hmac
import re
import secrets
import sqlite3
from pathlib import Path
from typing import Any


PROJECT_ROOT = Path(__file__).resolve().parents[2]
AUTH_DIR = PROJECT_ROOT / "data" / "auth"
DATABASE_PATH = AUTH_DIR / "users.sqlite3"
SESSION_SECRET_PATH = AUTH_DIR / "session.key"
EMAIL_PATTERN = re.compile(r"^[^\s@]+@[^\s@]+\.[^\s@]+$")
SCRYPT_N = 2**14
SCRYPT_R = 8
SCRYPT_P = 1
PASSWORD_HASH_BYTES = 32


class AccountError(ValueError):
    """Erreur de validation, de connexion ou de création de compte."""


def load_or_create_session_secret() -> str:
    """Charge une clé de session locale persistante ou en crée une aléatoire."""
    AUTH_DIR.mkdir(parents=True, exist_ok=True)
    try:
        secret = SESSION_SECRET_PATH.read_text(encoding="utf-8").strip()
    except FileNotFoundError:
        secret = ""
    if secret:
        return secret

    generated = secrets.token_urlsafe(48)
    try:
        with SESSION_SECRET_PATH.open("x", encoding="utf-8") as handle:
            handle.write(generated)
        return generated
    except FileExistsError:
        return SESSION_SECRET_PATH.read_text(encoding="utf-8").strip()


def initialize_auth_database() -> None:
    """Crée la base et la table des comptes si elles n'existent pas."""
    AUTH_DIR.mkdir(parents=True, exist_ok=True)
    with sqlite3.connect(DATABASE_PATH) as connection:
        connection.execute(
            """
            CREATE TABLE IF NOT EXISTS users (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                email TEXT NOT NULL UNIQUE COLLATE NOCASE,
                password_salt BLOB NOT NULL,
                password_hash BLOB NOT NULL,
                created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
            )
            """
        )


def _normalize_email(email: str) -> str:
    cleaned = str(email).strip().casefold()
    if len(cleaned) > 254 or not EMAIL_PATTERN.fullmatch(cleaned):
        raise AccountError("Saisissez une adresse e-mail valide.")
    return cleaned


def _password_hash(password: str, salt: bytes) -> bytes:
    return hashlib.scrypt(
        password.encode("utf-8"),
        salt=salt,
        n=SCRYPT_N,
        r=SCRYPT_R,
        p=SCRYPT_P,
        dklen=PASSWORD_HASH_BYTES,
    )


def create_account(email: str, password: str) -> dict[str, Any]:
    """Crée un compte local; le mot de passe brut n'est jamais sauvegardé."""
    cleaned_email = _normalize_email(email)
    if len(password) < 10:
        raise AccountError("Choisissez un mot de passe d'au moins 10 caractères.")
    if len(password) > 1024:
        raise AccountError("Le mot de passe est trop long.")

    salt = secrets.token_bytes(16)
    digest = _password_hash(password, salt)
    try:
        with sqlite3.connect(DATABASE_PATH) as connection:
            cursor = connection.execute(
                "INSERT INTO users (email, password_salt, password_hash) VALUES (?, ?, ?)",
                (cleaned_email, salt, digest),
            )
            user_id = cursor.lastrowid
    except sqlite3.IntegrityError as exc:
        raise AccountError("Un compte existe déjà avec cette adresse e-mail.") from exc

    return {"id": user_id, "email": cleaned_email}


def authenticate_account(email: str, password: str) -> dict[str, Any]:
    """Vérifie l'adresse et le mot de passe sans révéler quel champ est incorrect."""
    cleaned_email = _normalize_email(email)
    if not password or len(password) > 1024:
        raise AccountError("Adresse e-mail ou mot de passe incorrect.")

    with sqlite3.connect(DATABASE_PATH) as connection:
        row = connection.execute(
            "SELECT id, email, password_salt, password_hash FROM users WHERE email = ?",
            (cleaned_email,),
        ).fetchone()
    if row is None:
        raise AccountError("Adresse e-mail ou mot de passe incorrect.")

    expected = bytes(row[3])
    actual = _password_hash(password, bytes(row[2]))
    if not hmac.compare_digest(actual, expected):
        raise AccountError("Adresse e-mail ou mot de passe incorrect.")
    return {"id": row[0], "email": row[1]}
