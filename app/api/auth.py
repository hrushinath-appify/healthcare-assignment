"""
Authentication API endpoints for Healthcare Chat API

Provides user registration, login, token management, and API key management
"""

from datetime import datetime, timedelta
from typing import List, Optional
from fastapi import APIRouter, Depends, HTTPException, status, Request
from sqlalchemy.orm import Session

from ..database.database import get_db
from ..database.models import User, APIKey
from ..auth.auth_service import auth_service
from ..auth.dependencies import get_current_active_user, get_current_superuser
from ..auth.models import (
    UserCreate, UserResponse, UserLogin, Token, TokenRefresh,
    APIKeyCreate, APIKeyResponse, UserUpdate
)
from ..config import settings

router = APIRouter()


@router.post("/auth/register", response_model=UserResponse, status_code=status.HTTP_201_CREATED)
async def register_user(
    user_data: UserCreate,
    db: Session = Depends(get_db)
):
    """
    Register a new user account.
    
    Creates a new user with the provided credentials. Username and email must be unique.
    """
    # Create user
    user = auth_service.create_user(
        db=db,
        username=user_data.username,
        email=user_data.email,
        password=user_data.password,
        full_name=user_data.full_name
    )
    
    if not user:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Username or email already registered"
        )
    
    return user


@router.post("/auth/login", response_model=Token)
async def login_user(
    login_data: UserLogin,
    request: Request,
    db: Session = Depends(get_db)
):
    """
    Authenticate user and return access/refresh tokens.
    
    Accepts username or email as login identifier.
    """
    # Authenticate user
    user = auth_service.authenticate_user(db, login_data.username, login_data.password)
    
    if not user:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Incorrect username/email or password",
            headers={"WWW-Authenticate": "Bearer"},
        )
    
    # Create tokens
    access_token = auth_service.create_access_token(
        data={"sub": user.username, "user_id": user.id}
    )
    
    refresh_token = auth_service.create_refresh_token(
        data={"sub": user.username, "user_id": user.id}
    )
    
    # Create user session for refresh token management
    user_agent = request.headers.get("user-agent")
    client_ip = request.client.host if request.client else None
    
    auth_service.create_user_session(
        db=db,
        user_id=user.id,
        refresh_token=refresh_token,
        user_agent=user_agent,
        ip_address=client_ip
    )
    
    return Token(
        access_token=access_token,
        refresh_token=refresh_token,
        expires_in=settings.jwt_access_token_expire_minutes * 60
    )


@router.post("/auth/refresh", response_model=Token)
async def refresh_token(
    token_data: TokenRefresh,
    request: Request,
    db: Session = Depends(get_db)
):
    """
    Refresh access token using refresh token.
    
    Returns a new access token if the refresh token is valid.
    """
    # Verify refresh token
    user = auth_service.verify_refresh_token(db, token_data.refresh_token)
    
    if not user:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid refresh token"
        )
    
    # Create new access token
    access_token = auth_service.create_access_token(
        data={"sub": user.username, "user_id": user.id}
    )
    
    return Token(
        access_token=access_token,
        refresh_token=token_data.refresh_token,  # Keep the same refresh token
        expires_in=settings.jwt_access_token_expire_minutes * 60
    )


@router.post("/auth/logout")
async def logout_user(
    token_data: TokenRefresh,
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_active_user)
):
    """
    Logout user by revoking refresh token.
    """
    success = auth_service.revoke_refresh_token(db, token_data.refresh_token)
    
    if success:
        return {"message": "Successfully logged out"}
    else:
        return {"message": "Token already revoked or invalid"}


@router.get("/auth/me", response_model=UserResponse)
async def get_current_user_profile(
    current_user: User = Depends(get_current_active_user)
):
    """
    Get current user's profile information.
    """
    return current_user


@router.put("/auth/me", response_model=UserResponse)
async def update_user_profile(
    user_update: UserUpdate,
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_active_user)
):
    """
    Update current user's profile information.
    """
    # Update user fields
    if user_update.email:
        # Check if email is already taken by another user
        existing_user = db.query(User).filter(
            User.email == user_update.email,
            User.id != current_user.id
        ).first()
        
        if existing_user:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="Email already registered"
            )
        
        current_user.email = user_update.email
    
    if user_update.full_name is not None:
        current_user.full_name = user_update.full_name
    
    if user_update.password:
        current_user.hashed_password = auth_service.get_password_hash(user_update.password)
    
    db.commit()
    db.refresh(current_user)
    
    return current_user


@router.post("/auth/api-keys", response_model=APIKeyResponse)
async def create_api_key(
    api_key_data: APIKeyCreate,
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_active_user)
):
    """
    Create a new API key for the current user.
    """
    api_key_record, api_key = auth_service.create_api_key(
        db=db,
        user_id=current_user.id,
        name=api_key_data.name,
        expires_at=api_key_data.expires_at
    )
    
    # Return the API key only once
    response = APIKeyResponse(
        id=api_key_record.id,
        name=api_key_record.name,
        key=api_key,  # Only shown once
        is_active=api_key_record.is_active,
        created_at=api_key_record.created_at,
        expires_at=api_key_record.expires_at
    )
    
    return response


@router.get("/auth/api-keys", response_model=List[APIKeyResponse])
async def list_api_keys(
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_active_user)
):
    """
    List all API keys for the current user.
    """
    api_keys = db.query(APIKey).filter(APIKey.user_id == current_user.id).all()
    
    return [
        APIKeyResponse(
            id=key.id,
            name=key.name,
            key=None,  # Never return the actual key after creation
            is_active=key.is_active,
            created_at=key.created_at,
            last_used=key.last_used,
            expires_at=key.expires_at
        )
        for key in api_keys
    ]


@router.delete("/auth/api-keys/{api_key_id}")
async def revoke_api_key(
    api_key_id: str,
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_active_user)
):
    """
    Revoke (deactivate) an API key.
    """
    success = auth_service.revoke_api_key(db, api_key_id, current_user.id)
    
    if not success:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="API key not found"
        )
    
    return {"message": "API key revoked successfully"}


# Admin endpoints
@router.get("/auth/users", response_model=List[UserResponse])
async def list_users(
    skip: int = 0,
    limit: int = 100,
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_superuser)
):
    """
    List all users (admin only).
    """
    users = db.query(User).offset(skip).limit(limit).all()
    return users


@router.get("/auth/users/{user_id}", response_model=UserResponse)
async def get_user_by_id(
    user_id: str,
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_superuser)
):
    """
    Get user by ID (admin only).
    """
    user = auth_service.get_user_by_id(db, user_id)
    
    if not user:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="User not found"
        )
    
    return user


@router.delete("/auth/users/{user_id}")
async def deactivate_user(
    user_id: str,
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_superuser)
):
    """
    Deactivate a user (admin only).
    """
    user = auth_service.get_user_by_id(db, user_id)
    
    if not user:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="User not found"
        )
    
    if user.id == current_user.id:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Cannot deactivate your own account"
        )
    
    user.is_active = False
    db.commit()
    
    return {"message": "User deactivated successfully"}


@router.get("/auth/status")
async def get_auth_status(
    db: Session = Depends(get_db)
):
    """
    Get authentication system status.
    """
    total_users = db.query(User).count()
    active_users = db.query(User).filter(User.is_active == True).count()
    total_api_keys = db.query(APIKey).count()
    active_api_keys = db.query(APIKey).filter(APIKey.is_active == True).count()
    
    return {
        "authentication_enabled": settings.require_authentication,
        "jwt_expiry_minutes": settings.jwt_access_token_expire_minutes,
        "statistics": {
            "total_users": total_users,
            "active_users": active_users,
            "total_api_keys": total_api_keys,
            "active_api_keys": active_api_keys
        }
    }