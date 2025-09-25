"""
Authentication dependencies for Healthcare Chat API

FastAPI dependencies for authentication and authorization
"""

from typing import Optional, Annotated
from fastapi import Depends, HTTPException, status, Security
from fastapi.security import HTTPBearer, HTTPAuthorizationCredentials, APIKeyHeader
from sqlalchemy.orm import Session

from ..database.database import get_db
from ..database.models import User
from .auth_service import auth_service
from .models import TokenData

# Security schemes
oauth2_scheme = HTTPBearer(auto_error=False)
api_key_header = APIKeyHeader(name="X-API-Key", auto_error=False)


async def get_current_user_optional(
    db: Session = Depends(get_db),
    token: Optional[HTTPAuthorizationCredentials] = Security(oauth2_scheme),
    api_key: Optional[str] = Security(api_key_header)
) -> Optional[User]:
    """
    Get current user from JWT token or API key (optional - returns None if not authenticated)
    """
    # Try JWT token first
    if token:
        token_data = auth_service.verify_token(token.credentials)
        if token_data and token_data.user_id:
            user = auth_service.get_user_by_id(db, token_data.user_id)
            if user and user.is_active:
                return user
    
    # Try API key
    if api_key:
        user = auth_service.verify_api_key(db, api_key)
        if user:
            return user
    
    return None


async def get_current_user(
    db: Session = Depends(get_db),
    token: Optional[HTTPAuthorizationCredentials] = Security(oauth2_scheme),
    api_key: Optional[str] = Security(api_key_header)
) -> User:
    """
    Get current user from JWT token or API key (required - raises 401 if not authenticated)
    """
    user = await get_current_user_optional(db, token, api_key)
    
    if user is None:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Could not validate credentials",
            headers={"WWW-Authenticate": "Bearer"},
        )
    
    return user


async def get_current_active_user(
    current_user: User = Depends(get_current_user)
) -> User:
    """
    Get current active user (ensures user is active)
    """
    if not current_user.is_active:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Inactive user"
        )
    return current_user


async def get_current_superuser(
    current_user: User = Depends(get_current_active_user)
) -> User:
    """
    Get current superuser (requires superuser privileges)
    """
    if not current_user.is_superuser:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Not enough permissions"
        )
    return current_user


def require_auth_if_enabled():
    """
    Conditional authentication requirement based on configuration
    """
    from ..config import settings
    
    if settings.require_authentication:
        return Depends(get_current_active_user)
    else:
        return Depends(get_current_user_optional)


# Type aliases for dependencies
CurrentUser = Annotated[User, Depends(get_current_active_user)]
CurrentUserOptional = Annotated[Optional[User], Depends(get_current_user_optional)]
CurrentSuperuser = Annotated[User, Depends(get_current_superuser)]
AuthRequired = Annotated[Optional[User], require_auth_if_enabled()]