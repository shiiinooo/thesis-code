import pandas as pd
import json
import random
import sys
import os
from typing import List, Dict, Tuple

# Add lib directory to path to import db_utils
sys.path.append(os.path.join(os.path.dirname(__file__), '..', 'lib'))
from db_utils import get_pg_connection_from_params, test_connection, get_database_info

class TestQueryGenerator:
    def __init__(self, connection_params: Dict):
        """Initialize with database connection parameters"""
        self.conn_params = connection_params
        self.conn = None
        self.test_queries = {}
        
    def connect(self):
        """Establish database connection"""
        try:
            # Test connection first
            if not test_connection(self.conn_params):
                return False
            
            self.conn = get_pg_connection_from_params(self.conn_params)
            
            # Get database info
            db_info = get_database_info(self.conn)
            if 'error' not in db_info:
                print(f"✅ Connected to database: {db_info.get('database_name', 'Unknown')}")
                print(f"📊 Database has {db_info.get('table_count', 0)} tables and {db_info.get('products_count', 0)} products")
            else:
                print("✅ Connected to database successfully")
                
        except Exception as e:
            print(f"❌ Error connecting to database: {e}")
            return False
        return True
    
    def close(self):
        """Close database connection"""
        if self.conn:
            self.conn.close()
            print("🔌 Database connection closed")
    
    def explore_database(self):
        """Explore database to understand available data"""
        print("🔍 Exploring database...")
        
        # Get sample product names
        product_query = """
        SELECT p.name, COUNT(*) as count 
        FROM products p 
        WHERE p.name IS NOT NULL 
        GROUP BY p.name 
        ORDER BY count DESC 
        LIMIT 20
        """
        
        # Get attribute keys and their frequency
        attribute_query = """
        SELECT pa.key, COUNT(*) as frequency,
               MIN(CAST(pv.numeric_value AS FLOAT)) as min_val,
               MAX(CAST(pv.numeric_value AS FLOAT)) as max_val,
               pv.unit
        FROM product_attributes pa
        JOIN product_values pv ON pa.id = pv.attribute_id
        WHERE pv.numeric_value IS NOT NULL
        GROUP BY pa.key, pv.unit
        ORDER BY frequency DESC
        LIMIT 15
        """
        
        # Get company locations
        location_query = """
        SELECT c.country, COUNT(*) as count
        FROM companies c
        WHERE c.country IS NOT NULL
        GROUP BY c.country
        ORDER BY count DESC
        LIMIT 10
        """
        
        # Get regions
        region_query = """
        SELECT c.region, COUNT(*) as count
        FROM companies c
        WHERE c.region IS NOT NULL
        GROUP BY c.region
        ORDER BY count DESC
        """
        
        # Get product tags
        product_tags_query = """
        SELECT pt.name, COUNT(*) as count
        FROM product_tags pt
        JOIN product_to_tags ptt ON pt.id = ptt.tag_id
        GROUP BY pt.name
        ORDER BY count DESC
        LIMIT 10
        """
        
        # Get company tags
        company_tags_query = """
        SELECT ct.name, COUNT(*) as count
        FROM company_tags ct
        JOIN company_to_tags ctt ON ct.id = ctt.tag_id
        GROUP BY ct.name
        ORDER BY count DESC
        LIMIT 10
        """
        
        try:
            cursor = self.conn.cursor()
            
            # Execute queries
            cursor.execute(product_query)
            products = cursor.fetchall()
            
            cursor.execute(attribute_query)
            attributes = cursor.fetchall()
            
            cursor.execute(location_query)
            countries = cursor.fetchall()
            
            cursor.execute(region_query)
            regions = cursor.fetchall()
            
            cursor.execute(product_tags_query)
            product_tags = cursor.fetchall()
            
            cursor.execute(company_tags_query)
            company_tags = cursor.fetchall()
            
            cursor.close()
            
            return {
                'products': products,
                'attributes': attributes,
                'countries': countries,
                'regions': regions,
                'product_tags': product_tags,
                'company_tags': company_tags
            }
            
        except Exception as e:
            print(f"❌ Error exploring database: {e}")
            return None
    
    def execute_sql_for_ids(self, sql_query: str) -> List[int]:
        """Execute SQL query and return list of product IDs"""
        try:
            cursor = self.conn.cursor()
            cursor.execute(sql_query)
            results = cursor.fetchall()
            cursor.close()
            
            # Extract product IDs from results
            product_ids = [row[0] for row in results if row[0] is not None]
            return product_ids
            
        except Exception as e:
            print(f"❌ Error executing query: {e}")
            print(f"   Query: {sql_query}")
            # Rollback transaction to prevent abortion
            self.conn.rollback()
            return []
    
    def generate_simple_product_queries(self, products: List[Tuple], count: int = 20) -> Dict[str, List[int]]:
        """Generate simple product search queries"""
        queries = {}
        
        # Use top products from database
        selected_products = random.sample(products[:15], min(count, len(products[:15])))
        
        for i, (product_name, _) in enumerate(selected_products):
            if i >= count:
                break
                
            query = f"Find {product_name.lower()}"
            
            sql = f"""
            SELECT DISTINCT p.id 
            FROM products p 
            WHERE p.name ILIKE '%{product_name.replace("'", "''")}%'
            """
            
            product_ids = self.execute_sql_for_ids(sql)
            queries[query] = product_ids
            
        return queries
    
    def generate_working_technical_queries(self, count: int = 40) -> Dict[str, List[int]]:
        """Generate technical specification queries based on working attribute combinations"""
        queries = {}
        
        try:
            cursor = self.conn.cursor()
            
            # Get products with good attribute coverage
            cursor.execute("""
                SELECT p.id, p.name, COUNT(pv.id) as attr_count
                FROM products p
                JOIN product_values pv ON p.id = pv.component_id
                WHERE pv.numeric_value IS NOT NULL
                GROUP BY p.id, p.name
                HAVING COUNT(pv.id) >= 3
                ORDER BY attr_count DESC
                LIMIT 20
            """)
            
            products_with_attrs = cursor.fetchall()
            
            # Generate single attribute queries
            for product_id, product_name, attr_count in products_with_attrs[:15]:
                if len(queries) >= count:
                    break
                    
                # Get attributes for this product
                cursor.execute("""
                    SELECT pa.key, pv.numeric_value, pv.unit
                    FROM product_values pv
                    JOIN product_attributes pa ON pv.attribute_id = pa.id
                    WHERE pv.component_id = %s AND pv.numeric_value IS NOT NULL
                    ORDER BY pa.key
                    LIMIT 3
                """, (product_id,))
                
                product_attrs = cursor.fetchall()
                
                for attr_key, attr_value, attr_unit in product_attrs:
                    if len(queries) >= count:
                        break
                        
                    # Generate different types of queries
                    operators = [
                        ("greater than", ">", 0.8),
                        ("less than", "<", 1.2),
                        ("equal to", "=", 1.0)
                    ]
                    
                    for op_text, op_sql, multiplier in operators:
                        if len(queries) >= count:
                            break
                            
                        test_value = float(attr_value) * multiplier
                        
                        # Format value appropriately
                        if test_value == int(test_value):
                            test_value = int(test_value)
                        else:
                            test_value = round(test_value, 2)
                        
                        unit_text = f" {attr_unit}" if attr_unit else ""
                        query = f"{product_name} with {attr_key} {op_text} {test_value}{unit_text}"
                        
                        sql = f"""
                        SELECT DISTINCT p.id 
                        FROM products p 
                        JOIN product_values pv ON p.id = pv.component_id
                        JOIN product_attributes pa ON pv.attribute_id = pa.id  
                        WHERE p.name ILIKE %s
                        AND pa.key ILIKE %s
                        AND CAST(pv.numeric_value AS FLOAT) {op_sql} %s
                        """
                        
                        cursor.execute(sql, (f'%{product_name}%', f'%{attr_key}%', test_value))
                        results = cursor.fetchall()
                        
                        if results:
                            product_ids = [r[0] for r in results]
                            queries[query] = product_ids
            
            cursor.close()
            
        except Exception as e:
            print(f"❌ Error generating working technical queries: {e}")
            self.conn.rollback()
        
        return queries
    
    def generate_working_multi_criteria_queries(self, count: int = 25) -> Dict[str, List[int]]:
        """Generate multi-criteria queries based on working attribute combinations"""
        queries = {}
        
        try:
            cursor = self.conn.cursor()
            
            # Get products with multiple attributes
            cursor.execute("""
                SELECT p.id, p.name, COUNT(pv.id) as attr_count
                FROM products p
                JOIN product_values pv ON p.id = pv.component_id
                WHERE pv.numeric_value IS NOT NULL
                GROUP BY p.id, p.name
                HAVING COUNT(pv.id) >= 2
                ORDER BY attr_count DESC
                LIMIT 15
            """)
            
            products_with_attrs = cursor.fetchall()
            
            for product_id, product_name, attr_count in products_with_attrs[:10]:
                if len(queries) >= count:
                    break
                    
                if attr_count >= 2:
                    # Get two attributes for this product
                    cursor.execute("""
                        SELECT pa.key, pv.numeric_value, pv.unit
                        FROM product_values pv
                        JOIN product_attributes pa ON pv.attribute_id = pa.id
                        WHERE pv.component_id = %s AND pv.numeric_value IS NOT NULL
                        ORDER BY pa.key
                        LIMIT 2
                    """, (product_id,))
                    
                    attrs = cursor.fetchall()
                    if len(attrs) >= 2:
                        attr1_key, attr1_val, attr1_unit = attrs[0]
                        attr2_key, attr2_val, attr2_unit = attrs[1]
                        
                        # Generate multi-criteria queries
                        test_val1 = round(float(attr1_val) * 0.8, 2)
                        test_val2 = round(float(attr2_val) * 1.2, 2)
                        
                        unit1_text = f" {attr1_unit}" if attr1_unit else ""
                        unit2_text = f" {attr2_unit}" if attr2_unit else ""
                        
                        query = f"{product_name} with {attr1_key} greater than {test_val1}{unit1_text} and {attr2_key} less than {test_val2}{unit2_text}"
                        
                        sql = f"""
                        SELECT DISTINCT p.id 
                        FROM products p 
                        JOIN product_values pv1 ON p.id = pv1.component_id
                        JOIN product_attributes pa1 ON pv1.attribute_id = pa1.id  
                        JOIN product_values pv2 ON p.id = pv2.component_id
                        JOIN product_attributes pa2 ON pv2.attribute_id = pa2.id  
                        WHERE p.name ILIKE %s
                        AND pa1.key ILIKE %s
                        AND CAST(pv1.numeric_value AS FLOAT) > %s
                        AND pa2.key ILIKE %s
                        AND CAST(pv2.numeric_value AS FLOAT) < %s
                        """
                        
                        cursor.execute(sql, (f'%{product_name}%', f'%{attr1_key}%', test_val1,
                                           f'%{attr2_key}%', test_val2))
                        results = cursor.fetchall()
                        
                        if results:
                            product_ids = [r[0] for r in results]
                            queries[query] = product_ids
            
            cursor.close()
            
        except Exception as e:
            print(f"❌ Error generating working multi-criteria queries: {e}")
            self.conn.rollback()
        
        return queries
    
    def generate_attribute_only_queries(self, count: int = 20) -> Dict[str, List[int]]:
        """Generate queries based only on attributes (without product names)"""
        queries = {}
        
        try:
            cursor = self.conn.cursor()
            
            # Get common attributes with good ranges
            cursor.execute("""
                SELECT pa.key, COUNT(*) as frequency,
                       MIN(CAST(pv.numeric_value AS FLOAT)) as min_val,
                       MAX(CAST(pv.numeric_value AS FLOAT)) as max_val,
                       pv.unit
                FROM product_attributes pa
                JOIN product_values pv ON pa.id = pv.attribute_id
                WHERE pv.numeric_value IS NOT NULL
                GROUP BY pa.key, pv.unit
                HAVING COUNT(*) >= 10
                ORDER BY frequency DESC
                LIMIT 10
            """)
            
            common_attrs = cursor.fetchall()
            
            for attr_key, freq, min_val, max_val, unit in common_attrs[:8]:
                if len(queries) >= count:
                    break
                    
                # Generate queries for common attributes
                test_values = [
                    min_val + (max_val - min_val) * 0.2,
                    min_val + (max_val - min_val) * 0.5,
                    min_val + (max_val - min_val) * 0.8
                ]
                
                for test_value in test_values:
                    if len(queries) >= count:
                        break
                        
                    test_value = round(test_value, 2)
                    unit_text = f" {unit}" if unit else ""
                    
                    query = f"Products with {attr_key} greater than {test_value}{unit_text}"
                    
                    sql = f"""
                    SELECT DISTINCT p.id 
                    FROM products p 
                    JOIN product_values pv ON p.id = pv.component_id
                    JOIN product_attributes pa ON pv.attribute_id = pa.id  
                    WHERE pa.key ILIKE %s
                    AND CAST(pv.numeric_value AS FLOAT) > %s
                    LIMIT 20
                    """
                    
                    cursor.execute(sql, (f'%{attr_key}%', test_value))
                    results = cursor.fetchall()
                    
                    if results:
                        product_ids = [r[0] for r in results]
                        queries[query] = product_ids
            
            cursor.close()
            
        except Exception as e:
            print(f"❌ Error generating attribute-only queries: {e}")
            self.conn.rollback()
        
        return queries
    
    def generate_technical_spec_queries(self, attributes: List[Tuple], products: List[Tuple], count: int = 30) -> Dict[str, List[int]]:
        """Generate technical specification queries (legacy method - now uses working queries)"""
        return self.generate_working_technical_queries(count)
    
    def generate_geographic_queries(self, countries: List[Tuple], products: List[Tuple], count: int = 20) -> Dict[str, List[int]]:
        """Generate geographic-based queries"""
        queries = {}
        
        for i in range(count):
            if not countries or not products:
                break
                
            product_name, _ = random.choice(products[:10])
            country, _ = random.choice(countries[:8])
            
            query = f"Companies manufacturing {product_name.lower()} in {country}"
            
            sql = f"""
            SELECT DISTINCT p.id
            FROM products p
            JOIN companies c ON p.company_id = c.id
            WHERE p.name ILIKE '%{product_name.replace("'", "''")}%'
            AND c.country ILIKE '%{country.replace("'", "''")}%'
            """
            
            product_ids = self.execute_sql_for_ids(sql)
            queries[query] = product_ids
            
        return queries
    
    def generate_multi_criteria_queries(self, attributes: List[Tuple], products: List[Tuple], count: int = 25) -> Dict[str, List[int]]:
        """Generate multi-criteria queries"""
        queries = {}
        
        numeric_attrs = [(key, min_val, max_val, unit) for key, freq, min_val, max_val, unit in attributes 
                        if min_val is not None and max_val is not None]
        
        for i in range(count):
            if len(numeric_attrs) < 2 or not products:
                break
                
            product_name, _ = random.choice(products[:10])
            attr1_key, min_val1, max_val1, unit1 = random.choice(numeric_attrs)
            attr2_key, min_val2, max_val2, unit2 = random.choice([attr for attr in numeric_attrs if attr[0] != attr1_key])
            
            # Generate test values
            test_val1 = round(min_val1 + (max_val1 - min_val1) * random.uniform(0.2, 0.8), 2)
            test_val2 = round(min_val2 + (max_val2 - min_val2) * random.uniform(0.2, 0.8), 2)
            
            op1 = random.choice([("greater than", ">"), ("less than", "<")])
            op2 = random.choice([("greater than", ">"), ("less than", "<")])
            
            # Include units in query if available
            unit1_text = f" {unit1}" if unit1 else ""
            unit2_text = f" {unit2}" if unit2 else ""
            query = f"{product_name} with {attr1_key} {op1[0]} {test_val1}{unit1_text} and {attr2_key} {op2[0]} {test_val2}{unit2_text}"
            
            sql = f"""
            SELECT DISTINCT p.id 
            FROM products p 
            JOIN product_values pv1 ON p.id = pv1.component_id
            JOIN product_attributes pa1 ON pv1.attribute_id = pa1.id  
            JOIN product_values pv2 ON p.id = pv2.component_id
            JOIN product_attributes pa2 ON pv2.attribute_id = pa2.id  
            WHERE p.name ILIKE '%{product_name.replace("'", "''")}%' 
            AND pa1.key ILIKE '%{attr1_key.replace("'", "''")}%'
            AND CAST(pv1.numeric_value AS FLOAT) {op1[1]} {test_val1}
            AND pa2.key ILIKE '%{attr2_key.replace("'", "''")}%'
            AND CAST(pv2.numeric_value AS FLOAT) {op2[1]} {test_val2}
            """
            
            product_ids = self.execute_sql_for_ids(sql)
            queries[query] = product_ids
            
        return queries
    
    def generate_tag_based_queries(self, product_tags: List[Tuple], company_tags: List[Tuple], count: int = 15) -> Dict[str, List[int]]:
        """Generate queries based on product and company tags"""
        queries = {}
        
        for i in range(count):
            if not product_tags or not company_tags:
                break
                
            # Random product tag and company tag
            product_tag_name, _ = random.choice(product_tags[:5])
            company_tag_name, _ = random.choice(company_tags[:5])
            
            query = f"Find {product_tag_name.lower()} from {company_tag_name.lower()} companies"
            
            sql = f"""
            SELECT DISTINCT p.id
            FROM products p
            JOIN product_to_tags ptt ON p.id = ptt.product_id
            JOIN product_tags pt ON ptt.tag_id = pt.id
            JOIN companies c ON p.company_id = c.id
            JOIN company_to_tags ctt ON c.id = ctt.company_id
            JOIN company_tags ct ON ctt.tag_id = ct.id
            WHERE pt.name ILIKE '%{product_tag_name.replace("'", "''")}%'
            AND ct.name ILIKE '%{company_tag_name.replace("'", "''")}%'
            """
            
            product_ids = self.execute_sql_for_ids(sql)
            queries[query] = product_ids
            
        return queries
    
    def generate_region_based_queries(self, regions: List[Tuple], products: List[Tuple], count: int = 10) -> Dict[str, List[int]]:
        """Generate queries based on company regions"""
        queries = {}
        
        for i in range(count):
            if not regions or not products:
                break
                
            product_name, _ = random.choice(products[:10])
            region, _ = random.choice(regions[:5])
            
            query = f"Find {product_name.lower()} from {region.lower()} region"
            
            sql = f"""
            SELECT DISTINCT p.id
            FROM products p
            JOIN companies c ON p.company_id = c.id
            WHERE p.name ILIKE '%{product_name.replace("'", "''")}%'
            AND c.region = '{region.replace("'", "''")}'
            """
            
            product_ids = self.execute_sql_for_ids(sql)
            queries[query] = product_ids
            
        return queries
    
    def generate_empty_queries(self, count: int = 5) -> Dict[str, List[int]]:
        """Generate queries that should return empty results"""
        empty_queries = {
            "Find unicorn propulsion systems": [],
            "Solar panels with mass greater than 999999g": [],
            "Companies manufacturing flux capacitors in Atlantis": [],
            "Batteries with height greater than 1000000mm": [],
            "Reaction wheels with diameter equal to -1mm": []
        }
        
        return dict(list(empty_queries.items())[:count])
    
    def generate_all_queries(self):
        """Generate all test queries"""
        print("🎯 Starting query generation...")
        
        # Explore database
        data = self.explore_database()
        if not data:
            return False
        
        print(f"📊 Found {len(data['products'])} product types")
        print(f"📊 Found {len(data['attributes'])} attribute types")
        print(f"📊 Found {len(data['countries'])} countries")
        print(f"📊 Found {len(data['regions'])} regions")
        print(f"📊 Found {len(data['product_tags'])} product tag types")
        print(f"📊 Found {len(data['company_tags'])} company tag types")
        
        # Generate different types of queries
        print("📝 Generating simple product queries...")
        simple_queries = self.generate_simple_product_queries(data['products'], 20)
        
        print("📝 Generating working technical specification queries...")
        tech_queries = self.generate_working_technical_queries(40)
        
        print("📝 Generating geographic queries...")
        geo_queries = self.generate_geographic_queries(data['countries'], data['products'], 20)
        
        print("📝 Generating working multi-criteria queries...")
        multi_queries = self.generate_working_multi_criteria_queries(25)
        
        print("📝 Generating attribute-only queries...")
        attr_only_queries = self.generate_attribute_only_queries(20)
        
        print("📝 Generating tag-based queries...")
        tag_queries = self.generate_tag_based_queries(data['product_tags'], data['company_tags'], 15)
        
        print("📝 Generating region-based queries...")
        region_queries = self.generate_region_based_queries(data['regions'], data['products'], 10)
        
        print("📝 Generating empty result queries...")
        empty_queries = self.generate_empty_queries(5)
        
        # Combine all queries
        self.test_queries = {
            **simple_queries,
            **tech_queries,
            **geo_queries,
            **multi_queries,
            **attr_only_queries,
            **tag_queries,
            **region_queries,
            **empty_queries
        }
        
        print(f"✅ Generated {len(self.test_queries)} total test queries")
        return True
    
    def save_to_json(self, filename: str = "test_queries_with_results.json"):
        """Save test queries and results to JSON file"""
        with open(filename, 'w', encoding='utf-8') as f:
            json.dump(self.test_queries, f, indent=2, ensure_ascii=False)
        print(f"💾 Saved test queries to {filename}")
    
    def print_summary(self):
        """Print summary of generated queries"""
        print("\n📋 Query Generation Summary:")
        print(f"Total queries: {len(self.test_queries)}")
        
        empty_count = sum(1 for ids in self.test_queries.values() if len(ids) == 0)
        non_empty_count = len(self.test_queries) - empty_count
        
        print(f"Queries with results: {non_empty_count}")
        print(f"Queries with empty results: {empty_count}")
        
        if self.test_queries:
            avg_results = sum(len(ids) for ids in self.test_queries.values()) / len(self.test_queries)
            print(f"Average results per query: {avg_results:.2f}")

def main():
    # Database connection parameters - can be overridden with environment variables
    conn_params = {
        'host': os.environ.get('DB_HOST', 'localhost'),
        'database': os.environ.get('DB_NAME', 'procureezy_ai_db'),
        'user': os.environ.get('DB_USER', 'myuser'),
        'password': os.environ.get('DB_PASSWORD', 'mypassword'),
        'port': int(os.environ.get('DB_PORT', '5432'))
    }
    
    print("🔧 Using database connection parameters:")
    print(f"   Host: {conn_params['host']}")
    print(f"   Database: {conn_params['database']}")
    print(f"   User: {conn_params['user']}")
    print(f"   Port: {conn_params['port']}")
    print("   Password: [hidden]")
    print("\n💡 You can override these with environment variables:")
    print("   DB_HOST, DB_NAME, DB_USER, DB_PASSWORD, DB_PORT")
    
    # Initialize generator
    generator = TestQueryGenerator(conn_params)
    
    # Connect to database
    if not generator.connect():
        return
    
    try:
        # Generate all test queries
        if generator.generate_all_queries():
            # Save results
            generator.save_to_json()
            
            # Print summary
            generator.print_summary()
            
            print("\n🎉 Test query generation completed successfully!")
            print("📁 Check 'test_queries_with_results.json' for the complete dataset")
        else:
            print("❌ Failed to generate queries")
            
    finally:
        # Always close connection
        generator.close()

if __name__ == "__main__":
    main()