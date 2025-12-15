"""Qdrant-based conversation management with user isolation."""
from typing import Dict, List, Optional
from datetime import datetime
import uuid
import logging
from qdrant_client import QdrantClient
from qdrant_client.http import models
from qdrant_client.http.models import PayloadSchemaType

from src.ingestion.qdrant_indexer import get_qdrant_client
from src.config.settings import QDRANT_COLLECTION_CONVERSATIONS

logger = logging.getLogger(__name__)


class QdrantConversationManager:
    """Manages conversation history in Qdrant with user isolation."""
    
    def __init__(self):
        """Initialize the conversation manager."""
        self.client = get_qdrant_client()
        self.collection_name = QDRANT_COLLECTION_CONVERSATIONS
        self._ensure_collection_exists()
    
    def _ensure_collection_exists(self):
        """Ensure conversations collection exists."""
        try:
            collections = self.client.get_collections().collections
            collection_names = [c.name for c in collections]
            
            if self.collection_name not in collection_names:
                logger.info(f"Creating Qdrant collection: {self.collection_name}")
                from qdrant_client.http.models import VectorParams, Distance
                # Create collection with optional vectors (we'll use dummy vectors)
                self.client.create_collection(
                    collection_name=self.collection_name,
                    vectors_config=VectorParams(
                        size=1,  # Dummy vector size for conversations
                        distance=Distance.COSINE,
                    ),
                )
                logger.info(f"Collection {self.collection_name} created")

                # Create index on user_id field for efficient filtering
                try:
                    self.client.create_payload_index(
                        collection_name=self.collection_name,
                        field_name="user_id",
                        field_schema=PayloadSchemaType.KEYWORD,
                    )
                    logger.info(f"Created payload index on 'user_id' for {self.collection_name}")
                except Exception as index_err:
                    logger.warning(f"Could not create payload index on 'user_id': {index_err}")
        except Exception as e:
            logger.error(f"Error ensuring collection exists: {e}")
            # If collection already exists, that's fine
            try:
                self.client.get_collection(self.collection_name)
                logger.info(f"Collection {self.collection_name} already exists")
            except:
                raise
    
    def create_conversation(
        self,
        user_id: str,
        display_name: Optional[str] = None,
    ) -> str:
        """
        Create a new conversation for a user.
        
        Args:
            user_id: User ID.
            display_name: Optional display name. If not provided, auto-generated.
            
        Returns:
            conversation_id (UUID string).
        """
        conversation_id = str(uuid.uuid4())
        
        if not display_name:
            display_name = f"Chat {datetime.now().strftime('%Y-%m-%d %H:%M')}"
        
        # Store conversation metadata in Qdrant
        self.client.upsert(
            collection_name=self.collection_name,
            points=[
                models.PointStruct(
                    id=conversation_id,
                    vector=[0.0],  # Dummy vector
                    payload={
                        "user_id": user_id,
                        "conversation_id": conversation_id,
                        "display_name": display_name,
                        "created_at": datetime.now().isoformat(),
                        "updated_at": datetime.now().isoformat(),
                        "message_count": 0,
                        "messages": [],
                    },
                )
            ],
        )
        
        logger.info(f"Created conversation {conversation_id} for user {user_id}")
        return conversation_id
    
    def add_message(
        self,
        user_id: str,
        conversation_id: str,
        role: str,
        content: str,
    ) -> None:
        """
        Add a message to a conversation.
        
        Args:
            user_id: User ID.
            conversation_id: Conversation ID.
            role: "user" or "assistant".
            content: Message content.
        """
        # Get existing conversation
        result = self.client.retrieve(
            collection_name=self.collection_name,
            ids=[conversation_id],
        )
        
        if not result:
            # Create conversation if doesn't exist
            self.create_conversation(user_id)
            result = self.client.retrieve(
                collection_name=self.collection_name,
                ids=[conversation_id],
            )
        
        if not result:
            raise ValueError(f"Conversation {conversation_id} not found")
        
        payload = result[0].payload
        messages = payload.get("messages", [])
        
        # Add new message
        message = {
            "role": role,
            "content": content,
            "timestamp": datetime.now().isoformat(),
        }
        messages.append(message)
        
        # Update display name if this is the first user message
        display_name = payload.get("display_name", "New Chat")
        if role == "user" and len(messages) == 1:
            display_name = content[:50] + ("..." if len(content) > 50 else "")
        
        # Update conversation
        self.client.upsert(
            collection_name=self.collection_name,
            points=[
                models.PointStruct(
                    id=conversation_id,
                    vector=[0.0],
                    payload={
                        **payload,
                        "messages": messages,
                        "display_name": display_name,
                        "message_count": len(messages),
                        "updated_at": datetime.now().isoformat(),
                    },
                )
            ],
        )
    
    def get_messages(self, user_id: str, conversation_id: str) -> List[Dict[str, str]]:
        """
        Get all messages for a conversation.
        
        Args:
            user_id: User ID.
            conversation_id: Conversation ID.
            
        Returns:
            List of message dicts.
        """
        result = self.client.retrieve(
            collection_name=self.collection_name,
            ids=[conversation_id],
        )
        
        if not result:
            return []
        
        payload = result[0].payload
        
        # Verify user owns this conversation
        if payload.get("user_id") != user_id:
            logger.warning(f"User {user_id} attempted to access conversation {conversation_id} owned by {payload.get('user_id')}")
            return []
        
        return payload.get("messages", [])
    
    def get_conversation_history(
        self,
        user_id: str,
        conversation_id: str,
    ) -> List[Dict[str, str]]:
        """
        Get conversation history formatted for LLM context.
        
        Args:
            user_id: User ID.
            conversation_id: Conversation ID.
            
        Returns:
            List of message dicts with role and content.
        """
        messages = self.get_messages(user_id, conversation_id)
        return [
            {"role": msg.get("role", "user"), "content": msg.get("content", "")}
            for msg in messages
        ]
    
    def delete_conversation(self, user_id: str, conversation_id: str) -> bool:
        """
        Delete a conversation.
        
        Args:
            user_id: User ID.
            conversation_id: Conversation ID.
            
        Returns:
            True if deleted, False if not found.
        """
        # Verify ownership
        result = self.client.retrieve(
            collection_name=self.collection_name,
            ids=[conversation_id],
        )
        
        if not result:
            return False
        
        payload = result[0].payload
        if payload.get("user_id") != user_id:
            logger.warning(f"User {user_id} attempted to delete conversation {conversation_id} owned by {payload.get('user_id')}")
            return False
        
        # Delete conversation
        self.client.delete(
            collection_name=self.collection_name,
            points_selector=models.PointIdsList(
                points=[conversation_id],
            ),
        )
        
        logger.info(f"Deleted conversation {conversation_id} for user {user_id}")
        return True
    
    def delete_all_conversations(self, user_id: str) -> int:
        """
        Delete all conversations for a user.
        
        Args:
            user_id: User ID.
            
        Returns:
            Number of conversations deleted.
        """
        # Get all conversations for user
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
            limit=10000,
        )
        
        if not results[0]:
            return 0
        
        conversation_ids = [point.id for point in results[0]]
        
        if conversation_ids:
            self.client.delete(
                collection_name=self.collection_name,
                points_selector=models.PointIdsList(points=conversation_ids),
            )
        
        logger.info(f"Deleted {len(conversation_ids)} conversations for user {user_id}")
        return len(conversation_ids)
    
    def list_conversations(self, user_id: str) -> List[Dict[str, any]]:
        """
        List all conversations for a user.
        
        Args:
            user_id: User ID.
            
        Returns:
            List of dicts with conversation_id, display_name, message_count.
        """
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
            limit=10000,
        )
        
        conversations = []
        for point in results[0]:
            payload = point.payload
            conversations.append({
                "conversation_id": payload.get("conversation_id", point.id),
                "display_name": payload.get("display_name", "Unnamed"),
                "message_count": payload.get("message_count", 0),
            })
        
        # Sort by message_count (most active first) or by conversation_id as fallback
        conversations.sort(
            key=lambda x: (x.get("message_count", 0), x.get("conversation_id", "")),
            reverse=True,
        )
        
        return conversations
    
    def get_display_name(self, user_id: str, conversation_id: str) -> str:
        """
        Get display name for a conversation.
        
        Args:
            user_id: User ID.
            conversation_id: Conversation ID.
            
        Returns:
            Display name.
        """
        result = self.client.retrieve(
            collection_name=self.collection_name,
            ids=[conversation_id],
        )
        
        if not result:
            return "Unnamed"
        
        payload = result[0].payload
        if payload.get("user_id") != user_id:
            return "Unnamed"
        
        return payload.get("display_name", "Unnamed")


# Global singleton instance
_conversation_manager = None


def get_conversation_manager() -> QdrantConversationManager:
    """Get the global conversation manager instance."""
    global _conversation_manager
    if _conversation_manager is None:
        _conversation_manager = QdrantConversationManager()
    return _conversation_manager

