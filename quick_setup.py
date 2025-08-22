# quick_setup.py - One-click setup for the chatbot
import os
import sys
import subprocess
from pathlib import Path

def install_package(package):
    """Install a Python package"""
    try:
        subprocess.check_call([sys.executable, '-m', 'pip', 'install', package])
        return True
    except subprocess.CalledProcessError:
        return False

def create_env_file():
    """Create .env file"""
    env_content = """# Multi-Model Chatbot Environment Variables

# REQUIRED: Replace with your actual API keys
GEMINI_API_KEY=your_google_gemini_api_key_here
DEEPSEEK_API_KEY=your_deepseek_api_key_here

# OPTIONAL: Configuration
CHAT_TEMPERATURE=0.7
CHAT_MAX_TOKENS=2000
CHAT_TOP_P=0.9
HTTP_TIMEOUT=30.0
"""
    
    with open('.env', 'w') as f:
        f.write(env_content)
    print("✅ Created .env file")

def create_requirements():
    """Create requirements.txt"""
    requirements = """fastapi>=0.100.0
uvicorn[standard]>=0.20.0
httpx>=0.24.0
python-dotenv>=1.0.0
pydantic>=2.0.0
langchain>=0.1.0
"""
    with open('requirements.txt', 'w') as f:
        f.write(requirements)
    print("✅ Created requirements.txt")

def main():
    print("🚀 Quick Setup for Multi-Model Chatbot")
    print("=" * 50)
    
    # Step 1: Create requirements.txt
    if not Path('requirements.txt').exists():
        create_requirements()
    
    # Step 2: Install dependencies
    print("📦 Installing dependencies...")
    packages = [
        'fastapi>=0.100.0',
        'uvicorn[standard]>=0.20.0', 
        'httpx>=0.24.0',
        'python-dotenv>=1.0.0',
        'pydantic>=2.0.0'
    ]
    
    for package in packages:
        print(f"   Installing {package}...")
        if install_package(package):
            print(f"   ✅ {package} installed")
        else:
            print(f"   ❌ Failed to install {package}")
    
    # Try to install langchain (optional)
    print("   Installing langchain (optional)...")
    if install_package('langchain>=0.1.0'):
        print("   ✅ langchain installed")
    else:
        print("   ⚠️  langchain installation failed - will use fallback classes")
    
    # Step 3: Create .env file
    if not Path('.env').exists():
        create_env_file()
    
    # Step 4: Check file structure
    print("\n📋 Checking files...")
    required_files = {
        'chatbot.py': '✅' if Path('chatbot.py').exists() else '❌ REQUIRED',
        'backend.py': '✅' if Path('backend.py').exists() else '❌ REQUIRED', 
        'index.html': '✅' if Path('index.html').exists() else '❌ REQUIRED',
        '.env': '✅' if Path('.env').exists() else '❌ REQUIRED'
    }
    
    for file, status in required_files.items():
        print(f"   {status} {file}")
    
    missing_files = [f for f, s in required_files.items() if '❌' in s]
    
    if missing_files:
        print(f"\n⚠️  Missing files: {', '.join(missing_files)}")
        print("Please save the artifacts from Claude as these filenames")
        return False
    
    # Step 5: Test imports
    print("\n🧪 Testing imports...")
    try:
        import fastapi
        import uvicorn
        print("   ✅ FastAPI and Uvicorn")
    except ImportError as e:
        print(f"   ❌ FastAPI/Uvicorn: {e}")
        return False
    
    try:
        import httpx
        print("   ✅ HTTP client")
    except ImportError:
        print("   ❌ HTTP client missing")
        return False
    
    try:
        from chatbot import MultiModelChatbot
        print("   ✅ Chatbot module")
    except ImportError as e:
        print(f"   ❌ Chatbot import failed: {e}")
        return False
    
    # Success!
    print("\n🎉 Setup Complete!")
    print("\n📝 Next steps:")
    print("1. Edit .env file with your actual API keys:")
    print("   - Gemini: https://makersuite.google.com/app/apikey")
    print("   - DeepSeek: https://platform.deepseek.com/api_keys")
    print("\n2. Start the server:")
    print("   python backend.py")
    print("\n3. Open browser to:")
    print("   http://localhost:8000")
    
    print("\n🔧 Or test the chatbot directly:")
    print("   python chatbot.py")
    
    return True

if __name__ == "__main__":
    success = main()
    if not success:
        print("\n❌ Setup failed. Please check the errors above.")
    else:
        # Ask if user wants to start the server
        if input("\n🚀 Start the server now? (y/N): ").lower() == 'y':
            try:
                import subprocess
                subprocess.run([sys.executable, 'backend.py'])
            except KeyboardInterrupt:
                print("\n👋 Server stopped")
            except Exception as e:
                print(f"\n❌ Server error: {e}")