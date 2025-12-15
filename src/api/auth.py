"""Authentication utilities with JWT tokens."""
from fastapi import Header, HTTPException, Cookie
from typing import Optional
import logging

from src.api.jwt_auth import verify_token

logger = logging.getLogger(__name__)


def get_user_id(
    authorization: Optional[str] = Header(None),
    token: Optional[str] = Cookie(None),
) -> str:
    """
    Get user ID from JWT token.
    
    Token can be provided via:
    - Authorization header: "Bearer <token>"
    - Cookie: "token=<token>"
    
    Args:
        authorization: Authorization header.
        token: Token cookie.
        
    Returns:
        User ID string.
        
    Raises:
        HTTPException: If authentication is required but token is invalid or missing.
    """
    # Try to get token from Authorization header
    jwt_token = None
    if authorization:
        parts = authorization.split()
        if len(parts) == 2 and parts[0].lower() == "bearer":
            jwt_token = parts[1]
    
    # Fallback to cookie
    if not jwt_token:
        jwt_token = token
    
    # Verify token
    if jwt_token:
        payload = verify_token(jwt_token)
        if payload:
            user_id = payload.get("user_id")
            username = payload.get("username")
            if user_id:
                logger.info(f"Authenticated user: {user_id} (username: {username})")
                return user_id
    
    # No valid token found - require authentication
    raise HTTPException(
        status_code=401,
        detail="Authentication required. Please log in to continue.",
        headers={"WWW-Authenticate": "Bearer"},
    )


def get_optional_user_id(
    authorization: Optional[str] = Header(None),
    token: Optional[str] = Cookie(None),
) -> Optional[str]:
    """
    Get user ID from JWT token (optional - returns None if not authenticated).
    
    Used for endpoints that work with or without authentication.
    
    Args:
        authorization: Authorization header.
        token: Token cookie.
        
    Returns:
        User ID string if authenticated, None otherwise.
    """
    try:
        return get_user_id(authorization=authorization, token=token)
    except HTTPException:
        return None

