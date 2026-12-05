"""User management with Qdrant storage."""
import hashlib
import hmac
import secrets
import uuid
from typing import Optional, Dict, Any
from datetime import datetime
import logging
from qdrant_client.http import models
from qdrant_client.http.models import PayloadSchemaType

from src.ingestion.qdrant_indexer import get_qdrant_client
from src.config.settings import QDRANT_COLLECTION_CONVERSATIONS

logger = logging.getLogger(__name__)


class UserManager:
    """Manages user accounts in Qdrant."""
    
    def __init__(self):
        """Initialize the user manager."""
        self.client = get_qdrant_client()
        self.collection_name = f"{QDRANT_COLLECTION_CONVERSATIONS}_users"
        self._ensure_collection_exists()
    
    def _ensure_collection_exists(self):
        """Ensure users collection exists."""
        try:
            collections = self.client.get_collections().collections
            collection_names = [c.name for c in collections]
            
            if self.collection_name not in collection_names:
                logger.info(f"Creating Qdrant collection: {self.collection_name}")
                from qdrant_client.http.models import VectorParams, Distance
                self.client.create_collection(
                    collection_name=self.collection_name,
                    vectors_config=VectorParams(
                        size=1,  # Dummy vector
                        distance=Distance.COSINE,
                    ),
                )
                logger.info(f"Collection {self.collection_name} created")

                # Create indexes
                try:
                    self.client.create_payload_index(
                        collection_name=self.collection_name,
                        field_name="username",
                        field_schema=PayloadSchemaType.KEYWORD,
                    )
                    self.client.create_payload_index(
                        collection_name=self.collection_name,
                        field_name="email",
                        field_schema=PayloadSchemaType.KEYWORD,
                    )
                    self.client.create_payload_index(
                        collection_name=self.collection_name,
                        field_name="user_id",
                        field_schema=PayloadSchemaType.KEYWORD,
                    )
                    logger.info(f"Created payload indexes for {self.collection_name}")
                except Exception as index_err:
                    logger.warning(f"Could not create payload indexes: {index_err}")
            
            # Ensure user_id index exists even if collection already existed
            try:
                self.client.create_payload_index(
                    collection_name=self.collection_name,
                    field_name="user_id",
                    field_schema=PayloadSchemaType.KEYWORD,
                )
                logger.info(f"Created user_id index for {self.collection_name}")
            except Exception as e:
                logger.debug(f"user_id index may already exist: {e}")
        except Exception as e:
            logger.error(f"Error ensuring collection exists: {e}")
            try:
                self.client.get_collection(self.collection_name)
                logger.info(f"Collection {self.collection_name} already exists")
            except:
                raise
    
    def _hash_password(self, password: str) -> str:
        """Hash a password with a unique salt and PBKDF2-HMAC-SHA256."""
        salt = secrets.token_hex(16)
        iterations = 600_000
        digest = hashlib.pbkdf2_hmac("sha256", password.encode(), bytes.fromhex(salt), iterations)
        return f"pbkdf2_sha256${iterations}${salt}${digest.hex()}"

    def _verify_password(self, password: str, stored: str) -> bool:
        if stored.startswith("pbkdf2_sha256$"):
            try:
                _, rounds, salt, expected = stored.split("$")
                iterations = int(rounds)
                if not 1 <= iterations <= 2_000_000:
                    return False
                digest = hashlib.pbkdf2_hmac("sha256", password.encode(), bytes.fromhex(salt), iterations)
                return hmac.compare_digest(digest.hex(), expected)
            except (ValueError, TypeError):
                return False
        # Legacy accounts are upgraded after a successful login.
        legacy = hashlib.sha256(password.encode()).hexdigest()
        return hmac.compare_digest(legacy, stored)

    
    def register_user(self, username: str, email: str, password: str) -> Dict[str, Any]:
        """
        Register a new user.
        
        Args:
            username: Username (must be unique).
            email: Email address (must be unique).
            password: Plain text password.
            
        Returns:
            Dict with user_id and user info.
            
        Raises:
            ValueError: If username or email already exists.
        """
        # Check if username exists
        if self.get_user_by_username(username):
            raise ValueError(f"Username '{username}' already exists")
        
        # Check if email exists
        if self.get_user_by_email(email):
            raise ValueError(f"Email '{email}' already exists")
        
        # Create user
        user_id = str(uuid.uuid4())
        password_hash = self._hash_password(password)
        
        user_data = {
            "user_id": user_id,
            "username": username.lower().strip(),
            "email": email.lower().strip(),
            "password_hash": password_hash,
            "created_at": datetime.now().isoformat(),
        }
        
        # Store in Qdrant
        self.client.upsert(
            collection_name=self.collection_name,
            points=[
                models.PointStruct(
                    id=int(hashlib.md5(user_id.encode()).hexdigest(), 16) % (2**63),
                    vector=[0.0],
                    payload=user_data,
                )
            ],
        )
        
        logger.info(f"Registered new user: {username} ({user_id})")
        
        return {
            "user_id": user_id,
            "username": username,
            "email": email,
            "created_at": user_data["created_at"],
        }
    
    def authenticate_user(self, username: str, password: str) -> Optional[Dict[str, Any]]:
        """
        Authenticate a user.
        
        Args:
            username: Username.
            password: Plain text password.
            
        Returns:
            User dict if authentication successful, None otherwise.
        """
        user = self.get_user_by_username(username)
        if not user:
            return None
        
        stored = user.get("password_hash", "")
        if not isinstance(stored, str) or not self._verify_password(password, stored):
            return None
        if not stored.startswith("pbkdf2_sha256$"):
            point_id = int(hashlib.md5(user["user_id"].encode()).hexdigest(), 16) % (2**63)
            self.client.set_payload(
                collection_name=self.collection_name,
                payload={"password_hash": self._hash_password(password)},
                points=[point_id], wait=True,
            )
        
        # Return user info (without password hash)
        return {
            "user_id": user["user_id"],
            "username": user["username"],
            "email": user["email"],
            "created_at": user.get("created_at"),
        }
    
    def get_user_by_username(self, username: str) -> Optional[Dict[str, Any]]:
        """Get user by username."""
        try:
            results = self.client.scroll(
                collection_name=self.collection_name,
                scroll_filter=models.Filter(
                    must=[
                        models.FieldCondition(
                            key="username",
                            match=models.MatchValue(value=username.lower().strip()),
                        ),
                    ]
                ),
                limit=1,
            )
            
            if results[0]:
                return results[0][0].payload
            return None
        except Exception as e:
            logger.error(f"Error getting user by username: {e}")
            return None
    
    def get_user_by_email(self, email: str) -> Optional[Dict[str, Any]]:
        """Get user by email."""
        try:
            results = self.client.scroll(
                collection_name=self.collection_name,
                scroll_filter=models.Filter(
                    must=[
                        models.FieldCondition(
                            key="email",
                            match=models.MatchValue(value=email.lower().strip()),
                        ),
                    ]
                ),
                limit=1,
            )
            
            if results[0]:
                return results[0][0].payload
            return None
        except Exception as e:
            logger.error(f"Error getting user by email: {e}")
            return None
    
    def get_user_by_id(self, user_id: str) -> Optional[Dict[str, Any]]:
        """Get user by user_id."""
        try:
            results = self.client.scroll(
                collection_name=self.collection_name,
                scroll_filter=models.Filter(
                    must=[
                        models.FieldCondition(
                            key="user_id",
                            match=models.MatchValue(value=user_id),
                        ),
                    ]
                ),
                limit=1,
            )
            
            if results[0]:
                user = results[0][0].payload.copy()
                user.pop("password_hash", None)
                return user
            return None
        except Exception as e:
            logger.error(f"Error getting user by ID: {e}")
            return None
    
    def change_password(self, user_id: str, old_password: str, new_password: str) -> bool:
        """
        Change user password.
        
        Args:
            user_id: User ID.
            old_password: Current password.
            new_password: New password.
            
        Returns:
            True if password changed successfully, False otherwise.
            
        Raises:
            ValueError: If old password is incorrect or new password is invalid.
        """
        user = self.get_user_by_id(user_id)
        if not user:
            raise ValueError("User not found")
        
        stored_password_hash = None
        
        results = self.client.scroll(
            collection_name=self.collection_name,
            scroll_filter=models.Filter(
                must=[
                    models.FieldCondition(
                        key="user_id",
                        match=models.MatchValue(value=user_id),
                    ),
                ]
            ),
            limit=1,
        )
        
        if results[0]:
            stored_password_hash = results[0][0].payload.get("password_hash")
        
        if not stored_password_hash or not self._verify_password(old_password, stored_password_hash):
            raise ValueError("Current password is incorrect")
        
        if len(new_password) < 6:
            raise ValueError("New password must be at least 6 characters long")
        
        new_password_hash = self._hash_password(new_password)
        
        point_id = int(hashlib.md5(user_id.encode()).hexdigest(), 16) % (2**63)
        user_data = results[0][0].payload.copy()
        user_data["password_hash"] = new_password_hash
        
        self.client.upsert(
            collection_name=self.collection_name,
            points=[
                models.PointStruct(
                    id=point_id,
                    vector=[0.0],
                    payload=user_data,
                )
            ],
        )
        
        logger.info(f"Password changed for user: {user_id}")
        return True


# Singleton instance
_user_manager: Optional[UserManager] = None


def get_user_manager() -> UserManager:
    """Get singleton user manager instance."""
    global _user_manager
    if _user_manager is None:
        _user_manager = UserManager()
    return _user_manager

