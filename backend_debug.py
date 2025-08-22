# backend.py - FastAPI server for the chatbot
import os
import sys
import asyncio
from typing import Optional
from pathlib import Path

from fastapi import FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from fastapi.responses import HTMLResponse, FileResponse
from pydantic import BaseModel
import uvicorn

# Load environment variables first
try:
    from dotenv import load_dotenv
    load_dotenv()
    print("✅ Environment variables loaded")
except ImportError:
    print("⚠️  python-dotenv not installed - environment variables from system only")
except Exception as e:
    print(f"⚠️  Error loading .env file: {e}")

# Import our chatbot with error handling
try:
    from chatbot.chatbot import MultiModelChatbot, ChatAgent, ModelProvider, validate_env_vars
    CHATBOT_AVAILABLE = True
    print("✅ Chatbot module imported successfully")
except ImportError as e:
    print(f"❌ Failed to import chatbot module: {e}")
    print("🔧 Make sure chatbot.py is in the same directory as backend.py")
    CHATBOT_AVAILABLE = False
    
    # Create dummy classes for development
    class ModelProvider:
        GEMINI = "gemini"
        DEEPSEEK = "deepseek"
    
    def validate_env_vars():
        return False

# Initialize FastAPI app
app = FastAPI(
    title="Multi-Model AI Chatbot API",
    description="A LangChain-powered chatbot with Gemini and DeepSeek support",
    version="1.0.0"
)

# Enable CORS for frontend
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # In production, specify your domain
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Global chatbot instance
chatbot: Optional[MultiModelChatbot] = None
agent: Optional[ChatAgent] = None

# Pydantic models for API
class ChatRequest(BaseModel):
    message: str
    provider: Optional[str] = "gemini"
    system_message: Optional[str] = None

class ChatResponse(BaseModel):
    response: str
    provider: str
    status: str = "success"

class StatusResponse(BaseModel):
    status: str
    gemini_available: bool
    deepseek_available: bool
    current_model: str

# Initialize chatbot on startup
@app.on_event("startup")
async def startup_event():
    global chatbot, agent
    
    print("🚀 Starting Multi-Model AI Chatbot Backend...")
    print(f"🐍 Python version: {os.sys.version}")
    print(f"📁 Working directory: {os.getcwd()}")
    print(f"📋 Files in directory: {list(Path('.').glob('*.py'))}")
    
    if not CHATBOT_AVAILABLE:
        print("⚠️  Running in DEMO MODE - chatbot module not available")
        print("   Create chatbot.py file to enable full functionality")
        return
    
    # Validate environment variables
    try:
        env_valid = validate_env_vars()
        print(f"🔐 Environment validation: {'✅ Passed' if env_valid else '⚠️ Issues found'}")
    except Exception as e:
        print(f"❌ Environment validation error: {e}")
        env_valid = False
    
    try:
        # Initialize chatbot
        chatbot = MultiModelChatbot.from_env()
        agent = ChatAgent(chatbot)
        
        # Add some useful tools
        def get_current_time():
            from datetime import datetime
            return datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        
        agent.add_tool("get_time", get_current_time, "Get current date and time")
        
        print("✅ Chatbot initialized successfully!")
        
    except Exception as e:
        print(f"❌ Error initializing chatbot: {e}")
        print("🔧 Please check your .env file and API keys")
        print("📄 Running in demo mode...")
        chatbot = None
        agent = None

# Cleanup on shutdown
@app.on_event("shutdown")
async def shutdown_event():
    global chatbot
    if chatbot:
        await chatbot.close()
        print("🛑 Chatbot shutdown complete")

# Serve static files (HTML, CSS, JS)
app.mount("/static", StaticFiles(directory="static"), name="static")

# API Endpoints
@app.get("/", response_class=HTMLResponse)
async def serve_frontend():
    """Serve the main HTML file"""
    html_file = Path("index.html")
    if html_file.exists():
        return FileResponse("index.html")
    else:
        return HTMLResponse("""
        <html>
            <head><title>Chatbot Frontend Missing</title></head>
            <body>
                <h1>Frontend Not Found</h1>
                <p>Please save the HTML frontend as 'index.html' in the same directory as this backend.py file.</p>
                <p>Or access the API directly at <a href="/docs">/docs</a></p>
            </body>
        </html>
        """)

@app.get("/health")
async def health_check() -> StatusResponse:
    """Check system health and API key status"""
    global chatbot
    
    if not chatbot:
        raise HTTPException(status_code=503, detail="Chatbot not initialized")
    
    return StatusResponse(
        status="healthy",
        gemini_available=bool(chatbot.gemini_api_key),
        deepseek_available=bool(chatbot.deepseek_api_key),
        current_model=chatbot.default_provider.value
    )

@app.post("/chat")
async def chat_endpoint(request: ChatRequest) -> ChatResponse:
    """Main chat endpoint"""
    global agent, chatbot
    
    if not CHATBOT_AVAILABLE:
        # Demo mode response
        demo_responses = {
            "gemini": f"🌟 [DEMO] Gemini would respond to: '{request.message}'. Please set up chatbot.py and API keys for real responses!",
            "deepseek": f"🧠 [DEMO] DeepSeek would analyze: '{request.message}'. Connect your API keys to get actual AI responses!"
        }
        
        provider_name = request.provider.lower()
        demo_response = demo_responses.get(provider_name, demo_responses["gemini"])
        
        return ChatResponse(
            response=demo_response,
            provider=provider_name,
            status="demo"
        )
    
    if not agent or not chatbot:
        raise HTTPException(status_code=503, detail="Chatbot not initialized - check your API keys in .env file")
    
    try:
        # Parse provider
        if request.provider.lower() == "gemini":
            provider = ModelProvider.GEMINI
        elif request.provider.lower() == "deepseek":
            provider = ModelProvider.DEEPSEEK
        else:
            raise ValueError(f"Unknown provider: {request.provider}")
        
        # Get response from agent
        response = await agent.run(request.message, provider)
        
        return ChatResponse(
            response=response,
            provider=provider.value,
            status="success"
        )
        
    except Exception as e:
        print(f"Error in chat endpoint: {e}")
        error_response = f"❌ Error: {str(e)}"
        if "API key" in str(e):
            error_response += "\n\n🔧 Please check your .env file and ensure your API keys are set correctly."
        
        return ChatResponse(
            response=error_response,
            provider=request.provider,
            status="error"
        )

@app.post("/clear")
async def clear_chat():
    """Clear chat history"""
    global chatbot
    
    if not chatbot:
        raise HTTPException(status_code=503, detail="Chatbot not initialized")
    
    chatbot.clear_memory()
    return {"status": "success", "message": "Chat history cleared"}

@app.get("/history")
async def get_history():
    """Get chat history"""
    global chatbot
    
    if not chatbot:
        raise HTTPException(status_code=503, detail="Chatbot not initialized")
    
    history = chatbot.get_memory()
    formatted_history = []
    
    for msg in history:
        formatted_history.append({
            "type": msg.__class__.__name__,
            "content": msg.content,
            "timestamp": getattr(msg, 'timestamp', None)
        })
    
    return {"history": formatted_history}

@app.post("/switch-model")
async def switch_model(provider: str):
    """Switch the default model"""
    global chatbot
    
    if not chatbot:
        raise HTTPException(status_code=503, detail="Chatbot not initialized")
    
    try:
        if provider.lower() == "gemini":
            chatbot.default_provider = ModelProvider.GEMINI
        elif provider.lower() == "deepseek":
            chatbot.default_provider = ModelProvider.DEEPSEEK
        else:
            raise ValueError(f"Unknown provider: {provider}")
        
        return {
            "status": "success", 
            "message": f"Switched to {provider.upper()}",
            "current_model": chatbot.default_provider.value
        }
        
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))

@app.get("/config")
async def get_config():
    """Get current configuration"""
    global chatbot
    
    if not chatbot:
        raise HTTPException(status_code=503, detail="Chatbot not initialized")
    
    return {
        "current_model": chatbot.default_provider.value,
        "temperature": chatbot.config.temperature,
        "max_tokens": chatbot.config.max_tokens,
        "top_p": chatbot.config.top_p,
        "gemini_available": bool(chatbot.gemini_api_key),
        "deepseek_available": bool(chatbot.deepseek_api_key)
    }

# Error handlers
@app.exception_handler(404)
async def not_found_handler(request: Request, exc):
    return {"error": "Endpoint not found", "path": request.url.path}

@app.exception_handler(500)
async def internal_error_handler(request: Request, exc):
    return {"error": "Internal server error", "detail": str(exc)}

def main():
    """Run the server"""
    print("\n" + "=" * 60)
    print("🌐 Multi-Model AI Chatbot Backend")
    print("=" * 60)
    print(f"🐍 Python: {sys.version}")
    print(f"📁 Directory: {os.getcwd()}")
    print()
    
    # Check dependencies
    try:
        import fastapi
        import uvicorn
        print(f"✅ FastAPI: {fastapi.__version__}")
        print(f"✅ Uvicorn: {uvicorn.__version__}")
    except ImportError as e:
        print(f"❌ Missing dependency: {e}")
        print("🔧 Install with: pip install fastapi uvicorn")
        return
    
    # Check for required files
    files_check = {
        "index.html": "Frontend file",
        ".env": "Environment variables",
        "chatbot.py": "Chatbot logic (optional - will run in demo mode)"
    }
    
    print("\n📋 File Check:")
    for file, desc in files_check.items():
        exists = Path(file).exists()
        status = "✅" if exists else ("⚠️" if file == "chatbot.py" else "❌")
        print(f"   {status} {file} - {desc}")
    
    # Check environment variables
    print("\n🔐 Environment Check:")
    env_vars = ["GEMINI_API_KEY", "DEEPSEEK_API_KEY"]
    for var in env_vars:
        value = os.getenv(var)
        if value and not value.startswith("your_"):
            print(f"   ✅ {var} - Set")
        else:
            print(f"   ❌ {var} - Not set or using template value")
    
    print("\n🚀 Starting Server...")
    print("📱 Frontend: http://localhost:8000")
    print("📚 API Docs: http://localhost:8000/docs")
    print("🔧 Admin: http://localhost:8000/redoc")
    print("\n💡 Tip: Press Ctrl+C to stop the server")
    print("=" * 60)
    
    try:
        uvicorn.run(
            "backend:app",
            host="0.0.0.0",
            port=8000,
            reload=False,  # Disable reload to avoid import issues
            log_level="info",
            access_log=True
        )
    except KeyboardInterrupt:
        print("\n👋 Server stopped by user")
    except Exception as e:
        print(f"\n❌ Server error: {e}")
        print("\n🔧 Common fixes:")
        print("   - Check if port 8000 is already in use")
        print("   - Make sure all files are in the correct directory")
        print("   - Install missing dependencies: pip install fastapi uvicorn")

if __name__ == "__main__":
    main()