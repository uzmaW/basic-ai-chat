
import os
import asyncio
from typing import Optional, Dict, Any, List
from dataclasses import dataclass
from enum import Enum
from pathlib import Path

# Environment variable loading
from dotenv import load_dotenv

# LangChain imports
from langchain.schema import BaseMessage, HumanMessage, AIMessage, SystemMessage
from langchain.callbacks.base import BaseCallbackHandler
from langchain.memory import ConversationBufferMemory
from langchain.schema.runnable import Runnable

# HTTP client for API calls
import httpx
import json

# Load environment variables from .env file
load_dotenv(dotenv_path=Path('../') / '.env')

# Alternative: Load from specific .env file
# load_dotenv(dotenv_path=Path('.') / '.env')

# Validate required environment variables
def validate_env_vars():
    """Validate that required environment variables are set"""
    required_vars = {
        'GEMINI_API_KEY': 'Google Gemini API key',
        'DEEPSEEK_API_KEY': 'DeepSeek API key'
    }
    
    missing_vars = []
    for var, description in required_vars.items():
        if not os.getenv(var):
            missing_vars.append(f"  {var}: {description}")
    
    if missing_vars:
        print("⚠️  Warning: Missing environment variables:")
        for var in missing_vars:
            print(var)
        print("\nCreate a .env file with the following format:")
        print("GEMINI_API_KEY=your_gemini_api_key_here")
        print("DEEPSEEK_API_KEY=your_deepseek_api_key_here")
        print("\nOr set them as system environment variables.")
        return False
    
    print("✅ Environment variables loaded successfully!")
    return True

class ModelProvider(Enum):
    GEMINI = "gemini"
    DEEPSEEK = "deepseek"

@dataclass
class ChatConfig:
    temperature: float = 0.7
    max_tokens: int = 2000
    top_p: float = 0.9
    
    @classmethod
    def from_env(cls):
        """Load configuration from environment variables"""
        return cls(
            temperature=float(os.getenv('CHAT_TEMPERATURE', '0.7')),
            max_tokens=int(os.getenv('CHAT_MAX_TOKENS', '2000')),
            top_p=float(os.getenv('CHAT_TOP_P', '0.9'))
        )

class MultiModelChatbot:
    """
    A LangChain-compatible chatbot that can use multiple AI providers
    """
    
    def __init__(self, 
                 gemini_api_key: Optional[str] = None,
                 deepseek_api_key: Optional[str] = None,
                 default_provider: ModelProvider = ModelProvider.GEMINI,
                 config: Optional[ChatConfig] = None):
        
        # Load API keys from environment or parameters
        self.gemini_api_key = gemini_api_key or os.getenv("GEMINI_API_KEY")
        self.deepseek_api_key = deepseek_api_key or os.getenv("DEEPSEEK_API_KEY")
        
        # Validate API keys
        if not self.gemini_api_key:
            print("⚠️  Warning: GEMINI_API_KEY not found")
        if not self.deepseek_api_key:
            print("⚠️  Warning: DEEPSEEK_API_KEY not found")
            
        self.default_provider = default_provider
        
        # Initialize memory
        self.memory = ConversationBufferMemory(
            memory_key="chat_history",
            return_messages=True
        )
        
        # Configuration from environment or provided config
        self.config = config or ChatConfig.from_env()
        
        # HTTP client with timeout from env
        timeout = float(os.getenv('HTTP_TIMEOUT', '30.0'))
        self.client = httpx.AsyncClient(timeout=timeout)
        
        print(f"🤖 Chatbot initialized with {self.default_provider.value} as default")
        print(f"📊 Config: temp={self.config.temperature}, max_tokens={self.config.max_tokens}")
    
    @classmethod
    def from_env(cls, default_provider: ModelProvider = ModelProvider.GEMINI):
        """
        Create chatbot instance loading all configuration from environment variables
        """
        # Validate environment first
        if not validate_env_vars():
            print("Proceeding with available configuration...")
        
        return cls(
            default_provider=default_provider,
            config=ChatConfig.from_env()
        )
    
    async def _call_gemini(self, messages: List[BaseMessage]) -> str:
        """Call Google Gemini API"""
        if not self.gemini_api_key:
            raise ValueError("Gemini API key not provided. Set GEMINI_API_KEY environment variable.")
        
        # Get model name from environment or use default
        model = os.getenv('GEMINI_MODEL', 'gemini-pro')
        url = f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent?key={self.gemini_api_key}"
        
        # Convert LangChain messages to Gemini format
        contents = []
        for msg in messages:
            if isinstance(msg, HumanMessage):
                contents.append({
                    "role": "user",
                    "parts": [{"text": msg.content}]
                })
            elif isinstance(msg, AIMessage):
                contents.append({
                    "role": "model",
                    "parts": [{"text": msg.content}]
                })
            elif isinstance(msg, SystemMessage):
                # Gemini handles system messages differently
                contents.insert(0, {
                    "role": "user",
                    "parts": [{"text": f"System: {msg.content}"}]
                })
        
        payload = {
            "contents": contents,
            "generationConfig": {
                "temperature": self.config.temperature,
                "maxOutputTokens": self.config.max_tokens,
                "topP": self.config.top_p
            }
        }
        
        response = await self.client.post(url, json=payload)
        response.raise_for_status()
        
        result = response.json()
        return result["candidates"][0]["content"]["parts"][0]["text"]
    
    async def _call_deepseek(self, messages: List[BaseMessage]) -> str:
        """Call DeepSeek API"""
        if not self.deepseek_api_key:
            raise ValueError("DeepSeek API key not provided. Set DEEPSEEK_API_KEY environment variable.")
        
        # Get API URL and model from environment or use defaults
        base_url = os.getenv('DEEPSEEK_BASE_URL', 'https://api.deepseek.com')
        model = os.getenv('DEEPSEEK_MODEL', 'deepseek-chat')
        url = f"{base_url}/chat/completions"
        
        # Convert LangChain messages to OpenAI format (DeepSeek is compatible)
        openai_messages = []
        for msg in messages:
            if isinstance(msg, HumanMessage):
                openai_messages.append({"role": "user", "content": msg.content})
            elif isinstance(msg, AIMessage):
                openai_messages.append({"role": "assistant", "content": msg.content})
            elif isinstance(msg, SystemMessage):
                openai_messages.append({"role": "system", "content": msg.content})
        
        payload = {
            "model": model,
            "messages": openai_messages,
            "temperature": self.config.temperature,
            "max_tokens": self.config.max_tokens,
            "top_p": self.config.top_p
        }
        
        headers = {
            "Authorization": f"Bearer {self.deepseek_api_key}",
            "Content-Type": "application/json"
        }
        
        response = await self.client.post(url, json=payload, headers=headers)
        response.raise_for_status()
        
        result = response.json()
        return result["choices"][0]["message"]["content"]
    
    async def chat(self, 
                  message: str, 
                  provider: Optional[ModelProvider] = None,
                  system_message: Optional[str] = None) -> str:
        """
        Send a chat message and get response
        """
        provider = provider or self.default_provider
        
        # Get chat history
        chat_history = self.memory.chat_memory.messages
        
        # Prepare messages
        messages = []
        
        # Add system message if provided
        if system_message:
            messages.append(SystemMessage(content=system_message))
        
        # Add chat history
        messages.extend(chat_history)
        
        # Add current user message
        messages.append(HumanMessage(content=message))
        
        # Call appropriate API
        try:
            if provider == ModelProvider.GEMINI:
                response = await self._call_gemini(messages)
            elif provider == ModelProvider.DEEPSEEK:
                response = await self._call_deepseek(messages)
            else:
                raise ValueError(f"Unknown provider: {provider}")
            
            # Save to memory
            self.memory.save_context(
                {"input": message},
                {"output": response}
            )
            
            return response
            
        except Exception as e:
            return f"Error: {str(e)}"
    
    async def chat_stream(self, 
                         message: str, 
                         provider: Optional[ModelProvider] = None,
                         system_message: Optional[str] = None):
        """
        Streaming chat (simplified implementation)
        """
        # For simplicity, we'll just return the full response
        # In a real implementation, you'd want proper streaming
        response = await self.chat(message, provider, system_message)
        yield response
    
    def clear_memory(self):
        """Clear chat history"""
        self.memory.clear()
    
    def get_memory(self) -> List[BaseMessage]:
        """Get current chat history"""
        return self.memory.chat_memory.messages
    
    def set_config(self, **kwargs):
        """Update configuration"""
        for key, value in kwargs.items():
            if hasattr(self.config, key):
                setattr(self.config, key, value)
    
    async def close(self):
        """Close HTTP client"""
        await self.client.aclose()

# Agent-like wrapper for more advanced functionality
class ChatAgent:
    """
    An agent wrapper that provides additional functionality
    """
    
    def __init__(self, chatbot: MultiModelChatbot):
        self.chatbot = chatbot
        self.tools = {}
        self.system_prompt = """You are a helpful AI assistant. You can:
1. Answer questions and have conversations
2. Help with various tasks
3. Switch between different AI models when needed

Always be helpful, accurate, and friendly."""
    
    def add_tool(self, name: str, func, description: str):
        """Add a tool/function the agent can use"""
        self.tools[name] = {
            "function": func,
            "description": description
        }
    
    async def run(self, 
                 user_input: str, 
                 provider: Optional[ModelProvider] = None) -> str:
        """
        Run the agent with user input
        """
        # Simple tool detection (in a real implementation, you'd use proper tool parsing)
        if user_input.lower().startswith("/switch"):
            parts = user_input.split()
            if len(parts) > 1:
                try:
                    new_provider = ModelProvider(parts[1].lower())
                    self.chatbot.default_provider = new_provider
                    return f"Switched to {new_provider.value} model"
                except ValueError:
                    return "Invalid model. Available: gemini, deepseek"
        
        elif user_input.lower() == "/clear":
            self.chatbot.clear_memory()
            return "Chat history cleared"
        
        elif user_input.lower() == "/history":
            history = self.chatbot.get_memory()
            if not history:
                return "No chat history"
            
            history_text = "Chat History:\n"
            for msg in history[-6:]:  # Show last 6 messages
                role = "User" if isinstance(msg, HumanMessage) else "AI"
                history_text += f"{role}: {msg.content[:100]}...\n"
            return history_text
        
        # Regular chat
        return await self.chatbot.chat(
            user_input, 
            provider=provider,
            system_message=self.system_prompt
        )

# Example usage and demo
async def demo():
    """
    Demo function showing how to use the chatbot
    """
    print("🤖 Multi-Model Chatbot Demo")
    print("=" * 50)
    
    # Initialize chatbot from environment variables
    chatbot = MultiModelChatbot.from_env(
        default_provider=ModelProvider.GEMINI
    )
    
    # Create agent
    agent = ChatAgent(chatbot)
    
    # Add a simple tool
    def get_time():
        from datetime import datetime
        return datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    
    agent.add_tool("get_time", get_time, "Get current time")
    
    print("Available commands:")
    print("- /switch gemini|deepseek - Switch AI model")
    print("- /clear - Clear chat history")
    print("- /history - Show chat history")
    print("- /config - Show current configuration")
    print("- /quit - Exit")
    print()
    
    try:
        while True:
            user_input = input("You: ").strip()
            
            if user_input.lower() in ['/quit', 'quit', 'exit']:
                break
            
            if user_input.lower() == '/config':
                print(f"Current Config:")
                print(f"  Model: {chatbot.default_provider.value}")
                print(f"  Temperature: {chatbot.config.temperature}")
                print(f"  Max Tokens: {chatbot.config.max_tokens}")
                print(f"  Top P: {chatbot.config.top_p}")
                print(f"  Gemini Key: {'✅ Set' if chatbot.gemini_api_key else '❌ Missing'}")
                print(f"  DeepSeek Key: {'✅ Set' if chatbot.deepseek_api_key else '❌ Missing'}")
                continue
            
            if not user_input:
                continue
            
            print("AI: ", end="", flush=True)
            response = await agent.run(user_input)
            print(response)
            print()
    
    except KeyboardInterrupt:
        print("\nGoodbye!")
    
    finally:
        await chatbot.close()

# Configuration helper
def setup_environment():
    """
    Helper function to create a .env file template
    """
    env_template = """# LangChain Multi-Model Chatbot Environment Variables

# Required API Keys
GEMINI_API_KEY=your_google_gemini_api_key_here
DEEPSEEK_API_KEY=your_deepseek_api_key_here

# Optional: Model Configuration
GEMINI_MODEL=gemini-pro
DEEPSEEK_MODEL=deepseek-chat
DEEPSEEK_BASE_URL=https://api.deepseek.com

# Optional: Chat Configuration
CHAT_TEMPERATURE=0.7
CHAT_MAX_TOKENS=2000
CHAT_TOP_P=0.9
HTTP_TIMEOUT=30.0

# Optional: Logging
LOG_LEVEL=INFO
"""
    
    env_file = Path('.env')
    if not env_file.exists():
        with open('.env', 'w') as f:
            f.write(env_template)
        print("✅ Created .env template file")
        print("📝 Please edit .env and add your API keys")
    else:
        print("📄 .env file already exists")
    
    print("\nEnvironment variable setup:")
    print("1. Get your Gemini API key from: https://makersuite.google.com/app/apikey")
    print("2. Get your DeepSeek API key from: https://platform.deepseek.com/api_keys")
    print("3. Edit the .env file with your actual API keys")
    print("4. Run the script again")

if __name__ == "__main__":
    # Check if API keys are available
    if not validate_env_vars():
        setup_environment()
        print("\n" + "="*50)
        print("Please set up your environment variables and run again")
    else:
        # Run demo
        asyncio.run(demo())