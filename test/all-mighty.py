#!/usr/bin/env python3
"""
All-Mighty Test Script: Comprehensive Evaluation of Three Search Approaches

This script runs RAG, Semantic, and Agentic approaches against the test queries
and generates comparison metrics and visualizations to determine the best approach.

Usage:
    python all-mighty.py

Output:
    - results_rag.json: RAG approach results
    - results_semantic.json: Semantic approach results  
    - results_agentic.json: Agentic approach results
    - comparison_metrics.json: Comparison metrics
    - plots/: Visualization plots
    - data/: Analysis data
"""

import json
import os
import sys
import time
import subprocess
import requests
from typing import Dict, List, Any, Optional
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from collections import defaultdict
import traceback

# Add parent directory to path for imports
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

# Import our approaches
from lib.db_utils import get_pg_connection, test_connection, get_database_info

# Import semantic search
try:
    from back.semantic.search import semantic_search
    SEMANTIC_AVAILABLE = True
except ImportError:
    print("⚠️  Semantic search not available - skipping")
    SEMANTIC_AVAILABLE = False

# Import RAG approach
try:
    from back.rag.backend import init_database, get_response
    RAG_AVAILABLE = True
except ImportError:
    print("⚠️  RAG approach not available - skipping")
    RAG_AVAILABLE = False

# Agentic approach via HTTP server (TS/Hono)
AGENTIC_AVAILABLE = True


class AllMightyTester:
    def __init__(self, test_file: str = "test_queries_with_results.json"):
        """Initialize the comprehensive tester"""
        self.test_file = test_file
        self.test_queries = {}
        self.results = {
            'rag': {},
            'semantic': {},
            'agentic': {}
        }
        self.metrics = {}
        
        # Base outputs directory (default to test_outputs)
        self.outputs_dir = os.environ.get("TEST_OUTPUTS_DIR", os.path.join(os.path.dirname(__file__), "test_outputs"))
        if not os.path.exists(self.outputs_dir):
            os.makedirs(self.outputs_dir)
            print(f"📁 Created directory: {self.outputs_dir}")

        # Create output subdirectories
        self.plots_dir = os.path.join(self.outputs_dir, "plots")
        self.data_dir = os.path.join(self.outputs_dir, "data")
        for directory in [self.plots_dir, self.data_dir]:
            if not os.path.exists(directory):
                os.makedirs(directory)
                print(f"📁 Created directory: {directory}")
        
        # Database connection
        self.db_url = os.environ.get("DATABASE_URL", "")
        
        # Load test queries
        self.load_test_queries()
        
    def load_test_queries(self):
        """Load test queries from JSON file"""
        try:
            with open(self.test_file, 'r') as f:
                self.test_queries = json.load(f)
            print(f"✅ Loaded {len(self.test_queries)} test queries")
        except FileNotFoundError:
            print(f"❌ Test file not found: {self.test_file}")
            sys.exit(1)
    
    def test_database_connection(self):
        """Test database connection"""
        print("🔍 Testing database connection...")
        if test_connection(database_url=self.db_url):
            print("✅ Database connection successful")
            return True
        else:
            print("❌ Database connection failed")
            return False
    
    def run_rag_approach(self):
        """Run RAG approach on all test queries"""
        if not RAG_AVAILABLE:
            print("⚠️  RAG approach not available - skipping")
            return
        
        print("🤖 Running RAG approach...")
        try:
            # Initialize database
            db = init_database(self.db_url)
            
            for i, (query, expected_results) in enumerate(self.test_queries.items()):
                print(f"  Processing query {i+1}/{len(self.test_queries)}: {query[:50]}...")
                
                try:
                    # Run RAG search
                    start_time = time.time()
                    response = get_response(query, db, [])
                    end_time = time.time()
                    
                    # Extract product IDs from response (this is a simplified approach)
                    # In a real scenario, you'd need to parse the response more carefully
                    found_ids = self.extract_ids_from_rag_response(response)
                    
                    self.results['rag'][query] = {
                        'found_ids': found_ids,
                        'expected_ids': expected_results,
                        'response': response,
                        'execution_time': end_time - start_time,
                        'found_count': len(found_ids),
                        'expected_count': len(expected_results)
                    }
                    
                except Exception as e:
                    print(f"    ⚠️  Query failed, continuing with empty results: {str(e)[:100]}...")
                    self.results['rag'][query] = {
                        'found_ids': [],
                        'expected_ids': expected_results,
                        'response': f"Error: {str(e)}",
                        'execution_time': 0,
                        'found_count': 0,
                        'expected_count': len(expected_results),
                        'error': str(e)
                    }
                
                # Small delay to avoid overwhelming the system
                time.sleep(0.05)
                
        except Exception as e:
            print(f"❌ RAG approach initialization failed: {e}")
            # Initialize empty results for all queries
            for query, expected_results in self.test_queries.items():
                self.results['rag'][query] = {
                    'found_ids': [],
                    'expected_ids': expected_results,
                    'response': f"Initialization Error: {str(e)}",
                    'execution_time': 0,
                    'found_count': 0,
                    'expected_count': len(expected_results),
                    'error': str(e)
                }
    
    def extract_ids_from_rag_response(self, response: str) -> List[int]:
        """Extract product IDs from RAG response, preferring structured output and avoiding year-like noise."""
        ids: List[int] = []
        # 0) Look for backend JSON_IDS trailer first
        try:
            import re
            m = re.search(r"JSON_IDS:\s*(\[.*\])\s*$", response, flags=re.DOTALL)
            if m:
                arr = json.loads(m.group(1))
                if isinstance(arr, list):
                    ids = [int(x) for x in arr if isinstance(x, int)]
                    if ids:
                        return ids[:20]
        except Exception:
            pass
        # 1) Try JSON
        try:
            parsed = json.loads(response)
            if isinstance(parsed, list):
                for item in parsed:
                    if isinstance(item, dict) and 'id' in item and isinstance(item['id'], int):
                        ids.append(int(item['id']))
            elif isinstance(parsed, dict):
                for key in ['results', 'products', 'data']:
                    arr = parsed.get(key)
                    if isinstance(arr, list):
                        for item in arr:
                            if isinstance(item, dict) and 'id' in item and isinstance(item['id'], int):
                                ids.append(int(item['id']))
        except Exception:
            pass

        # 2) Labeled id fallback
        if not ids:
            try:
                import re
                labeled = re.findall(r'(?i)\bid\s*[:=\s]\s*(\d{3,})\b', response)
                seen = set()
                for tok in labeled:
                    val = int(tok)
                    if 1 <= val <= 10000000 and val not in seen:
                        ids.append(val)
                        seen.add(val)
            except Exception:
                pass

        return ids[:20]
    
    def run_semantic_approach(self):
        """Run semantic approach on all test queries"""
        if not SEMANTIC_AVAILABLE:
            print("⚠️  Semantic approach not available - skipping")
            return
        
        print("🧠 Running semantic approach...")
        
        for i, (query, expected_results) in enumerate(self.test_queries.items()):
            print(f"  Processing query {i+1}/{len(self.test_queries)}: {query[:50]}...")
            
            try:
                # Run semantic search
                start_time = time.time()
                results = semantic_search(
                    query=query,
                    top_k=20,
                    database_url=self.db_url
                )
                end_time = time.time()
                
                # Extract IDs from results
                found_ids = [r['id'] for r in results if 'id' in r]
                
                self.results['semantic'][query] = {
                    'found_ids': found_ids,
                    'expected_ids': expected_results,
                    'results': results,
                    'execution_time': end_time - start_time,
                    'found_count': len(found_ids),
                    'expected_count': len(expected_results)
                }
                
            except Exception as e:
                print(f"    ⚠️  Query failed, continuing with empty results: {str(e)[:100]}...")
                self.results['semantic'][query] = {
                    'found_ids': [],
                    'expected_ids': expected_results,
                    'results': [],
                    'execution_time': 0,
                    'found_count': 0,
                    'expected_count': len(expected_results),
                    'error': str(e)
                }
            
            # Small delay to avoid overwhelming the system
            time.sleep(0.1)

    
    def run_agentic_approach(self):
        """Run agentic approach on all test queries"""
        if not AGENTIC_AVAILABLE:
            print("⚠️  Agentic approach not available - skipping")
            return

        print("🎯 Running agentic approach (HTTP server)...")

        SERVER_URL = os.environ.get("AGENTIC_SERVER", "http://localhost:3001")

        # Health check
        try:
            hc = requests.get(f"{SERVER_URL}/health", timeout=5)
            hc.raise_for_status()
        except Exception as e:
            print(f"❌ Agentic server not reachable at {SERVER_URL}: {e}")
            print("   Start it with: bun run back/agentic/server.ts")
            return

        for i, (query, expected_results) in enumerate(self.test_queries.items()):
            print(f"  Processing query {i+1}/{len(self.test_queries)}: {query[:50]}...")

            try:
                start_time = time.time()
                r = requests.post(f"{SERVER_URL}/search", json={"query": query}, timeout=60)
                r.raise_for_status()
                data = r.json()
                end_time = time.time()

                found_ids = data.get("product_ids", [])

                self.results['agentic'][query] = {
                    'found_ids': found_ids,
                    'expected_ids': expected_results,
                    'results': data.get('raw', []),
                    'execution_time': end_time - start_time,
                    'found_count': len(found_ids),
                    'expected_count': len(expected_results)
                }

            except Exception as e:
                print(f"    ⚠️  Query failed, continuing with empty results: {str(e)[:100]}...")
                self.results['agentic'][query] = {
                    'found_ids': [],
                    'expected_ids': expected_results,
                    'results': [],
                    'execution_time': 0,
                    'found_count': 0,
                    'expected_count': len(expected_results),
                    'error': str(e)
                }

            time.sleep(0.05)
    
    def calculate_metrics(self):
        """Calculate comprehensive metrics for all approaches"""
        print("📊 Calculating metrics...")
        
        self.metrics = {
            'overall': {},
            'by_approach': {},
            'by_query_type': {}
        }
        
        # Calculate overall metrics for each approach
        for approach in ['rag', 'semantic', 'agentic']:
            if approach not in self.results or not self.results[approach]:
                continue
                
            approach_results = self.results[approach]
            
            # Basic metrics
            total_queries = len(approach_results)
            successful_queries = sum(1 for r in approach_results.values() if 'error' not in r)
            total_found = sum(r.get('found_count', 0) for r in approach_results.values())
            total_expected = sum(r.get('expected_count', 0) for r in approach_results.values())
            total_time = sum(r.get('execution_time', 0) for r in approach_results.values())
            
            # Precision and recall
            total_relevant_found = 0
            for query, result in approach_results.items():
                if 'error' not in result:
                    found_ids = set(result.get('found_ids', []))
                    expected_ids = set(result.get('expected_ids', []))
                    relevant_found = len(found_ids.intersection(expected_ids))
                    total_relevant_found += relevant_found
            
            precision = total_relevant_found / total_found if total_found > 0 else 0
            recall = total_relevant_found / total_expected if total_expected > 0 else 0
            f1_score = 2 * (precision * recall) / (precision + recall) if (precision + recall) > 0 else 0
            
            self.metrics['by_approach'][approach] = {
                'total_queries': total_queries,
                'successful_queries': successful_queries,
                'success_rate': successful_queries / total_queries if total_queries > 0 else 0,
                'total_found': total_found,
                'total_expected': total_expected,
                'precision': precision,
                'recall': recall,
                'f1_score': f1_score,
                'avg_execution_time': total_time / total_queries if total_queries > 0 else 0,
                'total_execution_time': total_time
            }
        
        # Calculate overall best approach
        best_f1 = 0
        best_approach = None
        
        for approach, metrics in self.metrics['by_approach'].items():
            if metrics['f1_score'] > best_f1:
                best_f1 = metrics['f1_score']
                best_approach = approach
        
        self.metrics['overall'] = {
            'best_approach': best_approach,
            'best_f1_score': best_f1,
            'total_test_queries': len(self.test_queries)
        }
    
    def save_results(self):
        """Save all results to JSON files"""
        print("💾 Saving results...")
        
        # Save individual approach results
        for approach in ['rag', 'semantic', 'agentic']:
            if self.results[approach]:
                # Save simplified mapping: query -> [ids]
                simplified = {
                    query: (data.get('found_ids') or [])
                    for query, data in self.results[approach].items()
                }
                filename = os.path.join(self.outputs_dir, f"results_{approach}.json")
                with open(filename, 'w') as f:
                    json.dump(simplified, f, indent=2)
                print(f"  ✅ Saved {filename} (query -> ids)")
        
        # Save comparison metrics
        with open(os.path.join(self.outputs_dir, "comparison_metrics.json"), 'w') as f:
            json.dump(self.metrics, f, indent=2)
        print(f"  ✅ Saved comparison_metrics.json to {self.outputs_dir}")
    
    def create_visualizations(self):
        """Create comprehensive visualizations"""
        print("📈 Creating visualizations...")
        
        # Set up plotting style
        plt.style.use('default')
        sns.set_palette("husl")
        
        # 1. Overall Performance Comparison
        self.plot_overall_performance()
        
        # 2. Precision-Recall Comparison
        self.plot_precision_recall()
        
        # 3. Execution Time Comparison
        self.plot_execution_times()
        
        # 4. Success Rate by Approach
        self.plot_success_rates()
        
        # 5. F1 Score Distribution
        self.plot_f1_distribution()
        
        # 6. Query-by-Query Comparison
        self.plot_query_comparison()
        
        print(f"  ✅ Created visualizations in {self.plots_dir}/")
    
    def plot_overall_performance(self):
        """Plot overall performance metrics"""
        approaches = list(self.metrics['by_approach'].keys())
        metrics = ['precision', 'recall', 'f1_score']
        
        fig, ax = plt.subplots(figsize=(12, 8))
        
        x = np.arange(len(approaches))
        width = 0.25
        
        for i, metric in enumerate(metrics):
            values = [self.metrics['by_approach'][app][metric] for app in approaches]
            ax.bar(x + i*width, values, width, label=metric.replace('_', ' ').title())
        
        ax.set_xlabel('Approach')
        ax.set_ylabel('Score')
        ax.set_title('Overall Performance Comparison')
        ax.set_xticks(x + width)
        ax.set_xticklabels([app.upper() for app in approaches])
        ax.legend()
        ax.grid(axis='y', alpha=0.3)
        
        plt.tight_layout()
        plt.savefig(os.path.join(self.plots_dir, '01_overall_performance.png'), dpi=300, bbox_inches='tight')
        plt.close()
    
    def plot_precision_recall(self):
        """Plot precision vs recall scatter plot"""
        fig, ax = plt.subplots(figsize=(10, 8))
        
        for approach in self.metrics['by_approach']:
            metrics = self.metrics['by_approach'][approach]
            ax.scatter(metrics['precision'], metrics['recall'], 
                      s=200, label=approach.upper(), alpha=0.7)
            ax.annotate(approach.upper(), 
                       (metrics['precision'], metrics['recall']),
                       xytext=(5, 5), textcoords='offset points')
        
        ax.set_xlabel('Precision')
        ax.set_ylabel('Recall')
        ax.set_title('Precision vs Recall by Approach')
        ax.legend()
        ax.grid(alpha=0.3)
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)
        
        plt.tight_layout()
        plt.savefig(os.path.join(self.plots_dir, '02_precision_recall.png'), dpi=300, bbox_inches='tight')
        plt.close()
    
    def plot_execution_times(self):
        """Plot execution time comparison"""
        approaches = list(self.metrics['by_approach'].keys())
        avg_times = [self.metrics['by_approach'][app]['avg_execution_time'] for app in approaches]
        total_times = [self.metrics['by_approach'][app]['total_execution_time'] for app in approaches]
        
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 6))
        
        # Average execution time
        bars1 = ax1.bar(approaches, avg_times, color='skyblue', alpha=0.7)
        ax1.set_title('Average Execution Time per Query')
        ax1.set_ylabel('Time (seconds)')
        ax1.grid(axis='y', alpha=0.3)
        
        # Add value labels on bars
        for bar, value in zip(bars1, avg_times):
            ax1.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01,
                    f'{value:.3f}s', ha='center', va='bottom')
        
        # Total execution time
        bars2 = ax2.bar(approaches, total_times, color='lightcoral', alpha=0.7)
        ax2.set_title('Total Execution Time')
        ax2.set_ylabel('Time (seconds)')
        ax2.grid(axis='y', alpha=0.3)
        
        # Add value labels on bars
        for bar, value in zip(bars2, total_times):
            ax2.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.1,
                    f'{value:.1f}s', ha='center', va='bottom')
        
        plt.tight_layout()
        plt.savefig(os.path.join(self.plots_dir, '03_execution_times.png'), dpi=300, bbox_inches='tight')
        plt.close()
    
    def plot_success_rates(self):
        """Plot success rates by approach"""
        approaches = list(self.metrics['by_approach'].keys())
        success_rates = [self.metrics['by_approach'][app]['success_rate'] for app in approaches]
        
        fig, ax = plt.subplots(figsize=(10, 6))
        
        bars = ax.bar(approaches, success_rates, color=['#FF6B6B', '#4ECDC4', '#45B7D1'], alpha=0.7)
        ax.set_title('Success Rate by Approach')
        ax.set_ylabel('Success Rate')
        ax.set_ylim(0, 1)
        ax.grid(axis='y', alpha=0.3)
        
        # Add percentage labels on bars
        for bar, rate in zip(bars, success_rates):
            ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01,
                    f'{rate:.1%}', ha='center', va='bottom', fontweight='bold')
        
        plt.tight_layout()
        plt.savefig(os.path.join(self.plots_dir, '04_success_rates.png'), dpi=300, bbox_inches='tight')
        plt.close()
    
    def plot_f1_distribution(self):
        """Plot F1 score distribution"""
        fig, ax = plt.subplots(figsize=(10, 6))
        
        f1_scores = []
        approach_labels = []
        
        for approach in self.metrics['by_approach']:
            # Calculate F1 scores for individual queries
            for query, result in self.results[approach].items():
                if 'error' not in result:
                    found_ids = set(result.get('found_ids', []))
                    expected_ids = set(result.get('expected_ids', []))
                    
                    if len(found_ids) > 0 and len(expected_ids) > 0:
                        precision = len(found_ids.intersection(expected_ids)) / len(found_ids)
                        recall = len(found_ids.intersection(expected_ids)) / len(expected_ids)
                        f1 = 2 * (precision * recall) / (precision + recall) if (precision + recall) > 0 else 0
                        
                        f1_scores.append(f1)
                        approach_labels.append(approach)
        
        # Create box plot
        df = pd.DataFrame({'F1_Score': f1_scores, 'Approach': approach_labels})
        sns.boxplot(data=df, x='Approach', y='F1_Score', ax=ax)
        
        ax.set_title('F1 Score Distribution by Approach')
        ax.set_ylabel('F1 Score')
        ax.grid(axis='y', alpha=0.3)
        
        plt.tight_layout()
        plt.savefig(os.path.join(self.plots_dir, '05_f1_distribution.png'), dpi=300, bbox_inches='tight')
        plt.close()
    
    def plot_query_comparison(self):
        """Plot query-by-query comparison"""
        # Get common queries that have results for all approaches
        common_queries = set(self.test_queries.keys())
        for approach in self.metrics['by_approach']:
            if approach in self.results:
                common_queries = common_queries.intersection(set(self.results[approach].keys()))
        
        if len(common_queries) == 0:
            print("  ⚠️  No common queries found for comparison")
            return
        
        # Limit to first 20 queries for readability
        common_queries = list(common_queries)[:20]
        
        fig, ax = plt.subplots(figsize=(15, 10))
        
        approaches = list(self.metrics['by_approach'].keys())
        x = np.arange(len(common_queries))
        width = 0.25
        
        for i, approach in enumerate(approaches):
            f1_scores = []
            for query in common_queries:
                if approach in self.results and query in self.results[approach]:
                    result = self.results[approach][query]
                    if 'error' not in result:
                        found_ids = set(result.get('found_ids', []))
                        expected_ids = set(result.get('expected_ids', []))
                        
                        if len(found_ids) > 0 and len(expected_ids) > 0:
                            precision = len(found_ids.intersection(expected_ids)) / len(found_ids)
                            recall = len(found_ids.intersection(expected_ids)) / len(expected_ids)
                            f1 = 2 * (precision * recall) / (precision + recall) if (precision + recall) > 0 else 0
                        else:
                            f1 = 0
                    else:
                        f1 = 0
                else:
                    f1 = 0
                f1_scores.append(f1)
            
            ax.bar(x + i*width, f1_scores, width, label=approach.upper(), alpha=0.7)
        
        ax.set_xlabel('Query Index')
        ax.set_ylabel('F1 Score')
        ax.set_title('Query-by-Query F1 Score Comparison')
        ax.set_xticks(x + width)
        ax.set_xticklabels([f'Q{i+1}' for i in range(len(common_queries))])
        ax.legend()
        ax.grid(axis='y', alpha=0.3)
        
        plt.tight_layout()
        plt.savefig(os.path.join(self.plots_dir, '06_query_comparison.png'), dpi=300, bbox_inches='tight')
        plt.close()
    
    def generate_summary_report(self):
        """Generate a comprehensive summary report"""
        print("📋 Generating summary report...")
        
        report = []
        report.append("=" * 60)
        report.append("ALL-MIGHTY TEST RESULTS SUMMARY")
        report.append("=" * 60)
        report.append("")
        
        # Overall summary
        report.append("📊 OVERALL SUMMARY:")
        report.append(f"   Total test queries: {self.metrics['overall']['total_test_queries']}")
        report.append(f"   Best approach: {self.metrics['overall']['best_approach'].upper()}")
        report.append(f"   Best F1 score: {self.metrics['overall']['best_f1_score']:.3f}")
        report.append("")
        
        # Detailed metrics by approach
        report.append("🔍 DETAILED METRICS BY APPROACH:")
        for approach, metrics in self.metrics['by_approach'].items():
            report.append(f"")
            report.append(f"   {approach.upper()}:")
            report.append(f"     Success rate: {metrics['success_rate']:.1%}")
            report.append(f"     Precision: {metrics['precision']:.3f}")
            report.append(f"     Recall: {metrics['recall']:.3f}")
            report.append(f"     F1 Score: {metrics['f1_score']:.3f}")
            report.append(f"     Avg execution time: {metrics['avg_execution_time']:.3f}s")
            report.append(f"     Total execution time: {metrics['total_execution_time']:.1f}s")
        
        report.append("")
        report.append("📁 OUTPUT FILES:")
        report.append("   - results_rag.json: RAG approach results")
        report.append("   - results_semantic.json: Semantic approach results")
        report.append("   - results_agentic.json: Agentic approach results")
        report.append("   - comparison_metrics.json: Comparison metrics")
        report.append("   - plots/: Visualization plots")
        report.append("   - data/: Analysis data")
        report.append("")
        report.append("=" * 60)
        
        # Save report
        report_path = os.path.join(self.outputs_dir, "test_summary_report.txt")
        with open(report_path, 'w') as f:
            f.write('\n'.join(report))
        
        # Print report
        print('\n'.join(report))
    
    def run_all_tests(self):
        """Run all tests and generate comprehensive analysis"""
        print("🚀 Starting All-Mighty Test Suite")
        print("=" * 50)
        
        # Test database connection
        if not self.test_database_connection():
            print("❌ Cannot proceed without database connection")
            return
        
        # Run all approaches
        self.run_rag_approach()
        self.run_semantic_approach()
        self.run_agentic_approach()
        
        # Calculate metrics
        self.calculate_metrics()
        
        # Save results
        self.save_results()
        
        # Create visualizations
        self.create_visualizations()
        
        # Generate summary report
        self.generate_summary_report()
        
        print("")
        print("🎉 All-Mighty Test Suite completed!")
        print(f"📊 Check the generated files and {self.plots_dir}/ for results")


def main():
    """Main function"""
    tester = AllMightyTester()
    tester.run_all_tests()


if __name__ == "__main__":
    main()
