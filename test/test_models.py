#!/usr/bin/env python3
"""
Test script to verify model configurations
"""

import os
import sys

# Add parent directory to path for imports
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

def test_rag_model():
    """Test RAG model configuration"""
    print("🔍 Testing RAG model configuration...")
    
    try:
        from lib.llm_providers import model_openai_gpt5_mini
        print("✅ OpenAI GPT-5-mini model imported successfully")
        
        # Check if API key is set
        if os.getenv("OPENAI_API_KEY"):
            print("✅ OPENAI_API_KEY environment variable is set")
        else:
            print("⚠️  OPENAI_API_KEY environment variable not set")
            
    except ImportError as e:
        print(f"❌ Failed to import RAG model: {e}")
        return False
    
    return True

def test_semantic_model():
    """Test semantic model configuration"""
    print("🔍 Testing semantic model configuration...")
    
    try:
        from back.semantic.search import semantic_search
        print("✅ Semantic search module imported successfully")
        
        # Test model loading
        from lib.db_utils import load_model
        model = load_model()
        print("✅ Sentence transformer model loaded successfully")
        
    except ImportError as e:
        print(f"❌ Failed to import semantic model: {e}")
        return False
    
    return True

def main():
    """Main test function"""
    print("🧪 Testing Model Configurations")
    print("=" * 40)
    
    # Test RAG model
    rag_ok = test_rag_model()
    print()
    
    # Test semantic model
    semantic_ok = test_semantic_model()
    print()
    
    # Summary
    print("📊 Test Summary:")
    print(f"   RAG (OpenAI GPT-5-mini): {'✅ PASS' if rag_ok else '❌ FAIL'}")
    print(f"   Semantic (Sentence Transformers): {'✅ PASS' if semantic_ok else '❌ FAIL'}")
    print(f"   Agentic (OpenAI GPT-5-mini): {'⚠️  Requires TypeScript setup'}")
    
    if not os.getenv("OPENAI_API_KEY"):
        print("\n⚠️  IMPORTANT: Set OPENAI_API_KEY environment variable to use GPT-5-mini")
        print("   export OPENAI_API_KEY='your-api-key-here'")

if __name__ == "__main__":
    main()
