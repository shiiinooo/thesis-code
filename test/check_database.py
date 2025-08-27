#!/usr/bin/env python3
"""
Check Database: Direct database queries to see if products exist
"""

import psycopg2
import os

DATABASE_URL = os.environ.get("DATABASE_URL", "")

def check_products(search_term):
    print(f"\n🔍 Checking database for: {search_term}")
    print("=" * 60)
    
    try:
        conn = psycopg2.connect(DATABASE_URL)
        cursor = conn.cursor()
        
        # Simple ILIKE search
        query = """
        SELECT id, name, overview 
        FROM products 
        WHERE name ILIKE %s OR overview ILIKE %s
        LIMIT 10
        """
        
        search_pattern = f"%{search_term}%"
        cursor.execute(query, (search_pattern, search_pattern))
        results = cursor.fetchall()
        
        print(f"Found {len(results)} products:")
        for row in results:
            print(f"  ID: {row[0]}, Name: {row[1]}")
            print(f"  Overview: {row[2][:100]}...")
            print()
        
        cursor.close()
        conn.close()
        
    except Exception as e:
        print(f"❌ Database error: {e}")

def main():
    # Check for the products that should be found
    search_terms = [
        "vibration testing",
        "cmg 75-75s",
        "microsat cmg", 
        "fine sun sensor",
        "cmg-8"  # This one works, let's compare
    ]
    
    for term in search_terms:
        check_products(term)

if __name__ == "__main__":
    main()
