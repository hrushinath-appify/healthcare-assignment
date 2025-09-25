"""
Authentication service for Healthcare Chat API

Handles JWT token creation, validation, password hashing, and user authentication
"""

import secrets
import hashlib
from datetime import datetime, timedelta
from typing import Optional, Union, Dict, Any
from jose import JWTError, jwt
from passlib.context import CryptContext
from passlib.hash import bcrypt
from sqlalchemy.orm import Session

from ..config import settings
from ..database.models import User, APIKey, UserSession
from .models import TokenData

# Password hashing context
pwd_context = CryptContext(schemes=["bcrypt"], deprecated="auto")

# JWT settings
ALGORITHM = settings.jwt_algorithm
SECRET_KEY = settings.jwt_secret_key
REFRESH_SECRET_KEY = settings.jwt_secret_key + "_refresh"


class AuthService:
    """Authentication service"""
    
    def __init__(self):
        self.pwd_context = pwd_context
    
    def verify_password(self, plain_password: str, hashed_password: str) -> bool:
        """Verify a password against its hash"""
        try:
            return self.pwd_context.verify(plain_password, hashed_password)
        except Exception:
            return False
    
    def get_password_hash(self, password: str) -> str:
        """Generate password hash"""
        return self.pwd_context.hash(password)
    
    def create_access_token(self, data: Dict[str, Any], expires_delta: Optional[timedelta] = None) -> str:
        """Create JWT access token"""
        to_encode = data.copy()
        
        if expires_delta:
            expire = datetime.utcnow() + expires_delta
        else:
            expire = datetime.utcnow() + timedelta(minutes=settings.jwt_access_token_expire_minutes)
        
        to_encode.update({"exp": expire, "type": "access"})
        encoded_jwt = jwt.encode(to_encode, SECRET_KEY, algorithm=ALGORITHM)
        return encoded_jwt
    
    def create_refresh_token(self, data: Dict[str, Any], expires_delta: Optional[timedelta] = None) -> str:
        """Create JWT refresh token"""
        to_encode = data.copy()
        
        if expires_delta:
            expire = datetime.utcnow() + expires_delta
        else:
            expire = datetime.utcnow() + timedelta(days=settings.jwt_refresh_token_expire_days)
        
        to_encode.update({"exp": expire, "type": "refresh"})
        encoded_jwt = jwt.encode(to_encode, REFRESH_SECRET_KEY, algorithm=ALGORITHM)
        return encoded_jwt
    
    def verify_token(self, token: str, token_type: str = "access") -> Optional[TokenData]:
        """Verify JWT token and return token data"""
        try:
            secret_key = SECRET_KEY if token_type == "access" else REFRESH_SECRET_KEY
            payload = jwt.decode(token, secret_key, algorithms=[ALGORITHM])
            
            # Check token type
            if payload.get("type") != token_type:
                return None
            
            username = payload.get("sub")
            user_id = payload.get("user_id")
            
            if username is None or user_id is None:
                return None
            
            token_data = TokenData(
                username=username,
                user_id=user_id,
                scopes=payload.get("scopes", [])
            )
            return token_data
            
        except JWTError:
            return None
    
    def authenticate_user(self, db: Session, username: str, password: str) -> Optional[User]:
        """Authenticate user with username/email and password"""
        try:
            # Try to find user by username or email
            user = db.query(User).filter(
                (User.username == username) | (User.email == username)
            ).first()
            
            if not user:
                return None
            
            if not self.verify_password(password, user.hashed_password):
                return None
            
            if not user.is_active:
                return None
            
            # Update last login
            user.last_login = datetime.utcnow()
            db.commit()
            
            return user
            
        except Exception:
            return None
    
    def create_user(self, db: Session, username: str, email: str, password: str, 
                   full_name: Optional[str] = None) -> Optional[User]:
        """Create a new user"""
        try:
            # Check if user already exists
            existing_user = db.query(User).filter(
                (User.username == username) | (User.email == email)
            ).first()
            
            if existing_user:
                return None
            
            # Create new user
            hashed_password = self.get_password_hash(password)
            user = User(
                username=username,
                email=email,
                hashed_password=hashed_password,
                full_name=full_name
            )
            
            db.add(user)
            db.commit()
            db.refresh(user)
            
            return user
            
        except Exception:
            db.rollback()
            return None
    
    def get_user_by_id(self, db: Session, user_id: str) -> Optional[User]:
        """Get user by ID"""
        return db.query(User).filter(User.id == user_id).first()
    
    def get_user_by_username(self, db: Session, username: str) -> Optional[User]:
        """Get user by username"""
        return db.query(User).filter(User.username == username).first()
    
    def create_api_key(self, db: Session, user_id: str, name: str, 
                      expires_at: Optional[datetime] = None) -> tuple[APIKey, str]:
        """Create API key for user"""
        # Generate random API key
        api_key = f"hc_{''.join(secrets.choice('abcdefghijklmnopqrstuvwxyz0123456789') for _ in range(32))}"
        
        # Hash the key for storage
        key_hash = hashlib.sha256(api_key.encode()).hexdigest()
        
        # Create API key record
        api_key_record = APIKey(
            user_id=user_id,
            key_hash=key_hash,
            name=name,
            expires_at=expires_at
        )
        
        db.add(api_key_record)
        db.commit()
        db.refresh(api_key_record)
        
        return api_key_record, api_key
    
    def verify_api_key(self, db: Session, api_key: str) -> Optional[User]:
        """Verify API key and return associated user"""
        try:
            # Hash the provided key
            key_hash = hashlib.sha256(api_key.encode()).hexdigest()
            
            # Find API key record
            api_key_record = db.query(APIKey).filter(
                APIKey.key_hash == key_hash,
                APIKey.is_active == True
            ).first()
            
            if not api_key_record:
                return None
            
            # Check expiration
            if api_key_record.expires_at and api_key_record.expires_at < datetime.utcnow():
                return None
            
            # Update last used
            api_key_record.last_used = datetime.utcnow()
            db.commit()
            
            # Get associated user
            user = self.get_user_by_id(db, api_key_record.user_id)
            if user and user.is_active:
                return user
            
            return None
            
        except Exception:
            return None
    
    def create_user_session(self, db: Session, user_id: str, refresh_token: str,
                           user_agent: Optional[str] = None, ip_address: Optional[str] = None) -> UserSession:
        """Create user session for refresh token management"""
        # Hash refresh token
        token_hash = hashlib.sha256(refresh_token.encode()).hexdigest()
        
        # Create session
        session = UserSession(
            user_id=user_id,
            refresh_token_hash=token_hash,
            expires_at=datetime.utcnow() + timedelta(days=settings.jwt_refresh_token_expire_days),
            user_agent=user_agent,
            ip_address=ip_address
        )
        
        db.add(session)
        db.commit()
        db.refresh(session)
        
        return session
    
    def verify_refresh_token(self, db: Session, refresh_token: str) -> Optional[User]:
        """Verify refresh token and return associated user"""
        try:
            # First verify JWT
            token_data = self.verify_token(refresh_token, "refresh")
            if not token_data:
                return None
            
            # Hash token for database lookup
            token_hash = hashlib.sha256(refresh_token.encode()).hexdigest()
            
            # Find session
            session = db.query(UserSession).filter(
                UserSession.refresh_token_hash == token_hash,
                UserSession.is_active == True,
                UserSession.expires_at > datetime.utcnow()
            ).first()
            
            if not session:
                return None
            
            # Update last used
            session.last_used = datetime.utcnow()
            db.commit()
            
            # Get user
            user = self.get_user_by_id(db, session.user_id)
            if user and user.is_active:
                return user
            
            return None
            
        except Exception:
            return None
    
    def revoke_refresh_token(self, db: Session, refresh_token: str) -> bool:
        """Revoke refresh token"""
        try:
            token_hash = hashlib.sha256(refresh_token.encode()).hexdigest()
            
            session = db.query(UserSession).filter(
                UserSession.refresh_token_hash == token_hash
            ).first()
            
            if session:
                session.is_active = False
                db.commit()
                return True
            
            return False
            
        except Exception:
            return False
    
    def revoke_api_key(self, db: Session, api_key_id: str, user_id: str) -> bool:
        """Revoke API key"""
        try:
            api_key = db.query(APIKey).filter(
                APIKey.id == api_key_id,
                APIKey.user_id == user_id
            ).first()
            
            if api_key:
                api_key.is_active = False
                db.commit()
                return True
            
            return False
            
        except Exception:
            return False


# Global auth service instance
auth_service = AuthService()