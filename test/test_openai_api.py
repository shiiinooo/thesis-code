#!/usr/bin/env python3
"""
Simple test to verify OpenAI API connection
"""

import os
from dotenv import load_dotenv

# Load environment variables
load_dotenv()

def main():
    """Simple OpenAI API test"""
    print("🧪 Simple OpenAI API Test")
    print("=" * 30)
    
    try:
        from openai import OpenAI
        
        # Check API key
        api_key = os.getenv("OPENAI_API_KEY")
        if not api_key:
            print("❌ OPENAI_API_KEY not found")
            return
        
        print(f"✅ API key found: {api_key[:10]}...")
        
        # Create client and test
        client = OpenAI(api_key=api_key)
        
        response = client.chat.completions.create(
            model="gpt-4.1",
            messages=[{"role": "user", "content": "Hi"}]
        )
        
        result = response.choices[0].message.content
        print(f"✅ API call successful: {result}")
        
    except Exception as e:
        print(f"❌ API call failed: {e}")

if __name__ == "__main__":
    main()
