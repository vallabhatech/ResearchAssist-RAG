"""In-memory conversation management."""
from typing import Dict, List, Optional
from datetime import datetime
import uuid
import logging

logger = logging.getLogger(__name__)


class ConversationManager:
    """Manages conversation history in memory."""
    
    def __init__(self):
        """Initialize the conversation manager."""
        # conversation_id -> list of messages
        self._conversations: Dict[str, List[Dict[str, str]]] = {}
        # conversation_id -> display_name
        self._display_names: Dict[str, str] = {}
    
    def create_conversation(self, display_name: Optional[str] = None) -> str:
        """
        Create a new conversation.
        
        Args:
            display_name: Optional display name. If not provided, auto-generated.
            
        Returns:
            conversation_id (UUID string).
        """
        conversation_id = str(uuid.uuid4())
        self._conversations[conversation_id] = []
        
        if display_name:
            self._display_names[conversation_id] = display_name
        else:
            # Auto-generate name
            self._display_names[conversation_id] = f"Chat {len(self._conversations)}"
        
        logger.info(f"Created conversation {conversation_id} with name '{self._display_names[conversation_id]}'")
        return conversation_id
    
    def add_message(
        self,
        conversation_id: str,
        role: str,
        content: str,
    ) -> None:
        """
        Add a message to a conversation.
        
        Args:
            conversation_id: Conversation ID.
            role: "user" or "assistant".
            content: Message content.
        """
        if conversation_id not in self._conversations:
            # Auto-create if doesn't exist
            self.create_conversation()
        
        message = {
            "role": role,
            "content": content,
            "timestamp": datetime.now().isoformat(),
        }
        self._conversations[conversation_id].append(message)
        
        # Update display name if this is the first user message
        if role == "user" and len(self._conversations[conversation_id]) == 1:
            # Use first 50 chars of question as display name
            short_name = content[:50] + ("..." if len(content) > 50 else "")
            self._display_names[conversation_id] = short_name
            logger.info(f"Updated display name for {conversation_id}: '{short_name}'")
    
    def get_messages(self, conversation_id: str) -> List[Dict[str, str]]:
        """
        Get all messages for a conversation.
        
        Args:
            conversation_id: Conversation ID.
            
        Returns:
            List of message dicts.
        """
        return self._conversations.get(conversation_id, [])
    
    def get_conversation_history(self, conversation_id: str) -> List[Dict[str, str]]:
        """
        Get conversation history formatted for LLM context.
        
        Args:
            conversation_id: Conversation ID.
            
        Returns:
            List of message dicts with role and content.
        """
        return [
            {"role": msg["role"], "content": msg["content"]}
            for msg in self._conversations.get(conversation_id, [])
        ]
    
    def delete_conversation(self, conversation_id: str) -> bool:
        """
        Delete a conversation.
        
        Args:
            conversation_id: Conversation ID.
            
        Returns:
            True if deleted, False if not found.
        """
        if conversation_id in self._conversations:
            del self._conversations[conversation_id]
            if conversation_id in self._display_names:
                del self._display_names[conversation_id]
            logger.info(f"Deleted conversation {conversation_id}")
            return True
        return False
    
    def delete_all_conversations(self) -> int:
        """
        Delete all conversations.
        
        Returns:
            Number of conversations deleted.
        """
        count = len(self._conversations)
        self._conversations.clear()
        self._display_names.clear()
        logger.info(f"Deleted all {count} conversations")
        return count
    
    def list_conversations(self) -> List[Dict[str, any]]:
        """
        List all conversations with metadata.
        
        Returns:
            List of dicts with conversation_id, display_name, message_count.
        """
        return [
            {
                "conversation_id": conv_id,
                "display_name": self._display_names.get(conv_id, "Unnamed"),
                "message_count": len(messages),
            }
            for conv_id, messages in self._conversations.items()
        ]
    
    def get_display_name(self, conversation_id: str) -> str:
        """
        Get display name for a conversation.
        
        Args:
            conversation_id: Conversation ID.
            
        Returns:
            Display name.
        """
        return self._display_names.get(conversation_id, "Unnamed")


# Global singleton instance
_conversation_manager = None


def get_conversation_manager() -> ConversationManager:
    """Get the global conversation manager instance."""
    global _conversation_manager
    if _conversation_manager is None:
        _conversation_manager = ConversationManager()
    return _conversation_manager

