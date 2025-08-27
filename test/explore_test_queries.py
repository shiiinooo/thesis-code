import json
import os
import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd
import numpy as np
from collections import Counter, defaultdict
import re
from typing import Dict, List, Tuple

# Set style for better plots
plt.style.use('default')
sns.set_palette("husl")

class TestQueryExplorer:
    def __init__(self, json_file: str = "test_queries_with_results.json"):
        """Initialize with the test queries JSON file"""
        self.json_file = json_file
        self.data = None
        self.df = None
        
        # Create plots directory
        self.plots_dir = "plots"
        if not os.path.exists(self.plots_dir):
            os.makedirs(self.plots_dir)
            print(f"📁 Created plots directory: {self.plots_dir}")
        
        self.load_data()
        
    def load_data(self):
        """Load and prepare the data"""
        print("📊 Loading test queries data...")
        with open(self.json_file, 'r') as f:
            self.data = json.load(f)
        
        # Convert to DataFrame for easier analysis
        self.df = pd.DataFrame([
            {
                'query': query,
                'result_count': len(results),
                'has_results': len(results) > 0,
                'query_type': self.classify_query_type(query),
                'query_length': len(query),
                'word_count': len(query.split())
            }
            for query, results in self.data.items()
        ])
        
        print(f"✅ Loaded {len(self.df)} queries")
        print(f"📊 Queries with results: {self.df['has_results'].sum()} ({self.df['has_results'].mean()*100:.1f}%)")
        print(f"📊 Average results per query: {self.df['result_count'].mean():.2f}")
    
    def classify_query_type(self, query: str) -> str:
        """Classify query type based on content"""
        query_lower = query.lower()
        
        if "with" in query_lower and any(op in query_lower for op in ["greater than", "less than", "equal to"]):
            if "and" in query_lower:
                return "Multi-Criteria"
            else:
                return "Single-Attribute"
        elif query_lower.startswith("find ") and "from" in query_lower:
            return "Tag-Based"
        elif query_lower.startswith("companies manufacturing"):
            return "Geographic"
        elif query_lower.startswith("find ") and "from" in query_lower and "region" in query_lower:
            return "Region-Based"
        elif query_lower.startswith("products with"):
            return "Attribute-Only"
        elif query_lower.startswith("find "):
            return "Simple-Product"
        else:
            return "Empty-Edge-Case"
    
    def plot_query_distribution(self):
        """Plot distribution of queries by type - individual plots"""
        
        # 1. Query type distribution
        plt.figure(figsize=(10, 8))
        type_counts = self.df['query_type'].value_counts()
        colors = plt.cm.Set3(np.linspace(0, 1, len(type_counts)))
        plt.pie(type_counts.values, labels=type_counts.index, autopct='%1.1f%%', colors=colors)
        plt.title('Query Type Distribution', fontsize=16, fontweight='bold')
        plt.savefig(os.path.join(self.plots_dir, '01_query_type_distribution.png'), dpi=300, bbox_inches='tight')
        plt.show()
        
        # 2. Results distribution
        plt.figure(figsize=(10, 6))
        result_ranges = pd.cut(self.df['result_count'], bins=[0, 1, 5, 10, 50, 100, 1000], 
                              labels=['0', '1-5', '6-10', '11-50', '51-100', '100+'])
        result_counts = result_ranges.value_counts()
        plt.bar(result_counts.index, result_counts.values, color='skyblue', alpha=0.8)
        plt.title('Results Count Distribution', fontsize=16, fontweight='bold')
        plt.xlabel('Number of Results', fontsize=12)
        plt.ylabel('Number of Queries', fontsize=12)
        plt.xticks(rotation=45)
        plt.grid(axis='y', alpha=0.3)
        plt.savefig(os.path.join(self.plots_dir, '02_results_distribution.png'), dpi=300, bbox_inches='tight')
        plt.show()
        
        # 3. Query length distribution
        plt.figure(figsize=(10, 6))
        plt.hist(self.df['query_length'], bins=20, color='lightgreen', alpha=0.7, edgecolor='black')
        plt.title('Query Length Distribution', fontsize=16, fontweight='bold')
        plt.xlabel('Query Length (characters)', fontsize=12)
        plt.ylabel('Number of Queries', fontsize=12)
        plt.grid(axis='y', alpha=0.3)
        plt.savefig(os.path.join(self.plots_dir, '03_query_length_distribution.png'), dpi=300, bbox_inches='tight')
        plt.show()
        
        # 4. Success rate by query type
        plt.figure(figsize=(12, 6))
        success_rates = self.df.groupby('query_type')['has_results'].mean().sort_values(ascending=False)
        bars = plt.bar(success_rates.index, success_rates.values * 100, color='orange', alpha=0.8)
        plt.title('Success Rate by Query Type', fontsize=16, fontweight='bold')
        plt.xlabel('Query Type', fontsize=12)
        plt.ylabel('Success Rate (%)', fontsize=12)
        plt.xticks(rotation=45)
        plt.grid(axis='y', alpha=0.3)
        
        # Add value labels on bars
        for bar in bars:
            height = bar.get_height()
            plt.text(bar.get_x() + bar.get_width()/2., height + 1,
                    f'{height:.1f}%', ha='center', va='bottom', fontweight='bold')
        
        plt.savefig(os.path.join(self.plots_dir, '04_success_rate_by_type.png'), dpi=300, bbox_inches='tight')
        plt.show()
    
    def plot_attribute_analysis(self):
        """Analyze attribute-based queries - individual plots"""
        # Extract attributes from queries
        attribute_queries = self.df[self.df['query_type'].isin(['Single-Attribute', 'Multi-Criteria', 'Attribute-Only'])]
        
        if len(attribute_queries) == 0:
            print("No attribute queries found")
            return
        
        # Extract attribute names
        attributes = []
        for query in attribute_queries['query']:
            # Extract attribute names using regex
            attr_matches = re.findall(r'with (\w+)\s+(?:greater than|less than|equal to)', query, re.IGNORECASE)
            attributes.extend(attr_matches)
        
        if not attributes:
            print("No attributes found in queries")
            return
        
        # 1. Attribute frequency
        plt.figure(figsize=(12, 6))
        attr_counts = Counter(attributes)
        top_attrs = dict(attr_counts.most_common(10))
        bars = plt.bar(top_attrs.keys(), top_attrs.values(), color='coral', alpha=0.8)
        plt.title('Most Common Attributes', fontsize=16, fontweight='bold')
        plt.xlabel('Attribute', fontsize=12)
        plt.ylabel('Frequency', fontsize=12)
        plt.xticks(rotation=45)
        plt.grid(axis='y', alpha=0.3)
        
        # Add value labels on bars
        for bar in bars:
            height = bar.get_height()
            plt.text(bar.get_x() + bar.get_width()/2., height + 0.1,
                    f'{int(height)}', ha='center', va='bottom', fontweight='bold')
        
        plt.savefig(os.path.join(self.plots_dir, '05_most_common_attributes.png'), dpi=300, bbox_inches='tight')
        plt.show()
        
        # 2. Results by attribute
        plt.figure(figsize=(12, 6))
        attr_results = defaultdict(list)
        for query, result_count in zip(attribute_queries['query'], attribute_queries['result_count']):
            attr_matches = re.findall(r'with (\w+)\s+(?:greater than|less than|equal to)', query, re.IGNORECASE)
            for attr in attr_matches:
                attr_results[attr].append(result_count)
        
        avg_results = {attr: np.mean(results) for attr, results in attr_results.items()}
        top_avg = dict(sorted(avg_results.items(), key=lambda x: x[1], reverse=True)[:10])
        bars = plt.bar(top_avg.keys(), top_avg.values(), color='lightblue', alpha=0.8)
        plt.title('Average Results by Attribute', fontsize=16, fontweight='bold')
        plt.xlabel('Attribute', fontsize=12)
        plt.ylabel('Average Results', fontsize=12)
        plt.xticks(rotation=45)
        plt.grid(axis='y', alpha=0.3)
        
        # Add value labels on bars
        for bar in bars:
            height = bar.get_height()
            plt.text(bar.get_x() + bar.get_width()/2., height + 0.1,
                    f'{height:.1f}', ha='center', va='bottom', fontweight='bold')
        
        plt.savefig(os.path.join(self.plots_dir, '06_avg_results_by_attribute.png'), dpi=300, bbox_inches='tight')
        plt.show()
        
        # 3. Success rate by attribute
        plt.figure(figsize=(12, 6))
        attr_success = defaultdict(list)
        for query, has_results in zip(attribute_queries['query'], attribute_queries['has_results']):
            attr_matches = re.findall(r'with (\w+)\s+(?:greater than|less than|equal to)', query, re.IGNORECASE)
            for attr in attr_matches:
                attr_success[attr].append(has_results)
        
        success_rates = {attr: np.mean(results) * 100 for attr, results in attr_success.items()}
        top_success = dict(sorted(success_rates.items(), key=lambda x: x[1], reverse=True)[:10])
        bars = plt.bar(top_success.keys(), top_success.values(), color='lightgreen', alpha=0.8)
        plt.title('Success Rate by Attribute', fontsize=16, fontweight='bold')
        plt.xlabel('Attribute', fontsize=12)
        plt.ylabel('Success Rate (%)', fontsize=12)
        plt.xticks(rotation=45)
        plt.grid(axis='y', alpha=0.3)
        
        # Add value labels on bars
        for bar in bars:
            height = bar.get_height()
            plt.text(bar.get_x() + bar.get_width()/2., height + 1,
                    f'{height:.1f}%', ha='center', va='bottom', fontweight='bold')
        
        plt.savefig(os.path.join(self.plots_dir, '07_success_rate_by_attribute.png'), dpi=300, bbox_inches='tight')
        plt.show()
        
        # 4. Query complexity analysis
        plt.figure(figsize=(12, 6))
        complexity_data = []
        for query_type in ['Single-Attribute', 'Multi-Criteria', 'Attribute-Only']:
            subset = self.df[self.df['query_type'] == query_type]
            complexity_data.append({
                'Type': query_type,
                'Avg_Length': subset['query_length'].mean(),
                'Avg_Word_Count': subset['word_count'].mean(),
                'Avg_Results': subset['result_count'].mean()
            })
        
        complexity_df = pd.DataFrame(complexity_data)
        x = np.arange(len(complexity_df))
        width = 0.25
        
        plt.bar(x - width, complexity_df['Avg_Length'], width, label='Avg Length', color='skyblue', alpha=0.8)
        plt.bar(x, complexity_df['Avg_Word_Count'] * 10, width, label='Avg Word Count (x10)', color='lightcoral', alpha=0.8)
        plt.bar(x + width, complexity_df['Avg_Results'], width, label='Avg Results', color='lightgreen', alpha=0.8)
        
        plt.xlabel('Query Type', fontsize=12)
        plt.ylabel('Average Values', fontsize=12)
        plt.title('Query Complexity Analysis', fontsize=16, fontweight='bold')
        plt.xticks(x, complexity_df['Type'], rotation=45)
        plt.legend()
        plt.grid(axis='y', alpha=0.3)
        plt.savefig(os.path.join(self.plots_dir, '08_query_complexity_analysis.png'), dpi=300, bbox_inches='tight')
        plt.show()
        
        # 5. Results distribution by query type
        plt.figure(figsize=(10, 6))
        for query_type in ['Single-Attribute', 'Multi-Criteria', 'Attribute-Only']:
            subset = self.df[self.df['query_type'] == query_type]
            plt.hist(subset['result_count'], bins=10, alpha=0.6, label=query_type, edgecolor='black')
        
        plt.xlabel('Number of Results', fontsize=12)
        plt.ylabel('Frequency', fontsize=12)
        plt.title('Results Distribution by Query Type', fontsize=16, fontweight='bold')
        plt.legend()
        plt.grid(axis='y', alpha=0.3)
        plt.savefig(os.path.join(self.plots_dir, '09_results_distribution_by_type.png'), dpi=300, bbox_inches='tight')
        plt.show()
    
    def plot_product_analysis(self):
        """Analyze product-related queries - individual plots"""
        # Extract product names from queries
        product_queries = self.df[self.df['query_type'] == 'Simple-Product']
        
        if len(product_queries) == 0:
            print("No product queries found")
            return
        
        # Extract product names
        products = []
        for query in product_queries['query']:
            # Extract product name after "Find "
            if query.lower().startswith('find '):
                product = query[5:].strip()  # Remove "Find " prefix
                products.append(product)
        
        # 1. Product frequency
        plt.figure(figsize=(14, 6))
        product_counts = Counter(products)
        top_products = dict(product_counts.most_common(15))
        bars = plt.bar(range(len(top_products)), top_products.values(), color='lightcoral', alpha=0.8)
        plt.title('Most Common Products', fontsize=16, fontweight='bold')
        plt.xlabel('Product', fontsize=12)
        plt.ylabel('Frequency', fontsize=12)
        plt.xticks(range(len(top_products)), list(top_products.keys()), rotation=45, ha='right')
        plt.grid(axis='y', alpha=0.3)
        
        # Add value labels on bars
        for bar in bars:
            height = bar.get_height()
            plt.text(bar.get_x() + bar.get_width()/2., height + 0.1,
                    f'{int(height)}', ha='center', va='bottom', fontweight='bold')
        
        plt.savefig(os.path.join(self.plots_dir, '10_most_common_products.png'), dpi=300, bbox_inches='tight')
        plt.show()
        
        # 2. Results by product
        plt.figure(figsize=(14, 6))
        product_results = defaultdict(list)
        for query, result_count in zip(product_queries['query'], product_queries['result_count']):
            if query.lower().startswith('find '):
                product = query[5:].strip()
                product_results[product].append(result_count)
        
        avg_results = {product: np.mean(results) for product, results in product_results.items()}
        top_avg = dict(sorted(avg_results.items(), key=lambda x: x[1], reverse=True)[:15])
        bars = plt.bar(range(len(top_avg)), top_avg.values(), color='lightblue', alpha=0.8)
        plt.title('Average Results by Product', fontsize=16, fontweight='bold')
        plt.xlabel('Product', fontsize=12)
        plt.ylabel('Average Results', fontsize=12)
        plt.xticks(range(len(top_avg)), list(top_avg.keys()), rotation=45, ha='right')
        plt.grid(axis='y', alpha=0.3)
        
        # Add value labels on bars
        for bar in bars:
            height = bar.get_height()
            plt.text(bar.get_x() + bar.get_width()/2., height + 0.5,
                    f'{height:.1f}', ha='center', va='bottom', fontweight='bold')
        
        plt.savefig(os.path.join(self.plots_dir, '11_avg_results_by_product.png'), dpi=300, bbox_inches='tight')
        plt.show()
        
        # 3. Success rate by product
        plt.figure(figsize=(14, 6))
        product_success = defaultdict(list)
        for query, has_results in zip(product_queries['query'], product_queries['has_results']):
            if query.lower().startswith('find '):
                product = query[5:].strip()
                product_success[product].append(has_results)
        
        success_rates = {product: np.mean(results) * 100 for product, results in product_success.items()}
        top_success = dict(sorted(success_rates.items(), key=lambda x: x[1], reverse=True)[:15])
        bars = plt.bar(range(len(top_success)), top_success.values(), color='lightgreen', alpha=0.8)
        plt.title('Success Rate by Product', fontsize=16, fontweight='bold')
        plt.xlabel('Product', fontsize=12)
        plt.ylabel('Success Rate (%)', fontsize=12)
        plt.xticks(range(len(top_success)), list(top_success.keys()), rotation=45, ha='right')
        plt.grid(axis='y', alpha=0.3)
        
        # Add value labels on bars
        for bar in bars:
            height = bar.get_height()
            plt.text(bar.get_x() + bar.get_width()/2., height + 1,
                    f'{height:.1f}%', ha='center', va='bottom', fontweight='bold')
        
        plt.savefig(os.path.join(self.plots_dir, '12_success_rate_by_product.png'), dpi=300, bbox_inches='tight')
        plt.show()
        
        # 4. Query length vs results
        plt.figure(figsize=(10, 6))
        plt.scatter(product_queries['query_length'], product_queries['result_count'], alpha=0.6, color='purple', s=50)
        plt.xlabel('Query Length (characters)', fontsize=12)
        plt.ylabel('Number of Results', fontsize=12)
        plt.title('Query Length vs Results', fontsize=16, fontweight='bold')
        plt.grid(alpha=0.3)
        plt.savefig(os.path.join(self.plots_dir, '13_query_length_vs_results.png'), dpi=300, bbox_inches='tight')
        plt.show()
    
    def generate_summary_report(self):
        """Generate a comprehensive summary report"""
        print("\n" + "="*60)
        print("📊 TEST QUERIES ANALYSIS SUMMARY")
        print("="*60)
        
        # Overall statistics
        print(f"\n📈 OVERALL STATISTICS:")
        print(f"   Total queries: {len(self.df)}")
        print(f"   Queries with results: {self.df['has_results'].sum()} ({self.df['has_results'].mean()*100:.1f}%)")
        print(f"   Queries with empty results: {(~self.df['has_results']).sum()} ({(~self.df['has_results']).mean()*100:.1f}%)")
        print(f"   Average results per query: {self.df['result_count'].mean():.2f}")
        print(f"   Median results per query: {self.df['result_count'].median():.2f}")
        print(f"   Average query length: {self.df['query_length'].mean():.1f} characters")
        print(f"   Average word count: {self.df['word_count'].mean():.1f} words")
        
        # Query type breakdown
        print(f"\n📋 QUERY TYPE BREAKDOWN:")
        type_stats = self.df.groupby('query_type').agg({
            'has_results': ['count', 'mean'],
            'result_count': ['mean', 'median'],
            'query_length': 'mean'
        }).round(2)
        
        for query_type in type_stats.index:
            count = type_stats.loc[query_type, ('has_results', 'count')]
            success_rate = type_stats.loc[query_type, ('has_results', 'mean')] * 100
            avg_results = type_stats.loc[query_type, ('result_count', 'mean')]
            avg_length = type_stats.loc[query_type, ('query_length', 'mean')]
            print(f"   {query_type}: {count} queries, {success_rate:.1f}% success, {avg_results:.1f} avg results, {avg_length:.1f} avg length")
        
        # Top performing queries
        print(f"\n🏆 TOP PERFORMING QUERIES:")
        top_queries = self.df.nlargest(10, 'result_count')[['query', 'result_count', 'query_type']]
        for _, row in top_queries.iterrows():
            print(f"   '{row['query']}' - {row['result_count']} results ({row['query_type']})")
        
        # Attribute analysis
        print(f"\n🔧 ATTRIBUTE ANALYSIS:")
        attribute_queries = self.df[self.df['query_type'].isin(['Single-Attribute', 'Multi-Criteria', 'Attribute-Only'])]
        if len(attribute_queries) > 0:
            attributes = []
            for query in attribute_queries['query']:
                attr_matches = re.findall(r'with (\w+)\s+(?:greater than|less than|equal to)', query, re.IGNORECASE)
                attributes.extend(attr_matches)
            
            if attributes:
                attr_counts = Counter(attributes)
                print(f"   Most common attributes:")
                for attr, count in attr_counts.most_common(5):
                    print(f"     {attr}: {count} occurrences")
        
        print("\n" + "="*60)
    
    def save_analysis_data(self):
        """Save analysis data to CSV files"""
        # Create data directory
        data_dir = "data"
        if not os.path.exists(data_dir):
            os.makedirs(data_dir)
            print(f"📁 Created data directory: {data_dir}")
        
        # Save main dataframe
        self.df.to_csv(os.path.join(data_dir, 'test_queries_analysis.csv'), index=False)
        
        # Save query type summary
        type_summary = self.df.groupby('query_type').agg({
            'has_results': ['count', 'mean'],
            'result_count': ['mean', 'median', 'std'],
            'query_length': ['mean', 'median'],
            'word_count': ['mean', 'median']
        }).round(2)
        type_summary.to_csv(os.path.join(data_dir, 'query_type_summary.csv'))
        
        # Save top queries
        top_queries = self.df.nlargest(20, 'result_count')[['query', 'result_count', 'query_type', 'has_results']]
        top_queries.to_csv(os.path.join(data_dir, 'top_performing_queries.csv'), index=False)
        
        print("💾 Analysis data saved to CSV files:")
        print(f"   - {data_dir}/test_queries_analysis.csv")
        print(f"   - {data_dir}/query_type_summary.csv")
        print(f"   - {data_dir}/top_performing_queries.csv")

def main():
    """Main function to run the analysis"""
    print("🔍 Starting Test Queries Analysis...")
    
    # Initialize explorer
    explorer = TestQueryExplorer()
    
    # Generate summary report
    explorer.generate_summary_report()
    
    # Create visualizations
    print("\n📊 Creating visualizations...")
    explorer.plot_query_distribution()
    explorer.plot_attribute_analysis()
    explorer.plot_product_analysis()
    
    # Save analysis data
    explorer.save_analysis_data()
    
    print("\n✅ Analysis complete! Check the generated PNG files and CSV files for detailed insights.")

if __name__ == "__main__":
    main()
