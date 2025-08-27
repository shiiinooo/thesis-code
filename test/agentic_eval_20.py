#!/usr/bin/env python3
"""
Agentic Evaluation Script: Test only the Agentic approach

This script runs the Agentic approach against the test queries
and generates metrics and visualizations.

Usage:
    python agentic_eval_20.py

Output:
    - results_agentic.json: Agentic approach results
    - agentic_test_report.txt: Test report
    - plots/: Visualization plots
"""

import json
import os
import sys
import time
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


class AgenticTester:
    def __init__(self, test_file: str = "test_queries_with_results.json"):
        """Initialize the agentic tester"""
        self.test_file = test_file
        self.test_queries = {}
        self.results = {}
        self.metrics = {}
        
        # Create output directories
        self.plots_dir = "plots"
        self.data_dir = "data"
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
    
    def run_agentic_approach(self):
        """Run agentic approach on all test queries"""
        print("🎯 Running agentic approach (HTTP server)...")

        SERVER_URL = os.environ.get("AGENTIC_SERVER", "http://localhost:3001")

        # Health check
        try:
            hc = requests.get(f"{SERVER_URL}/health", timeout=5)
            hc.raise_for_status()
            print("✅ Agentic server is reachable")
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

                self.results[query] = {
                    'found_ids': found_ids,
                    'expected_ids': expected_results,
                    'results': data.get('raw', []),
                    'execution_time': end_time - start_time,
                    'found_count': len(found_ids),
                    'expected_count': len(expected_results)
                }

            except Exception as e:
                print(f"    ⚠️  Query failed, continuing with empty results: {str(e)[:100]}...")
                self.results[query] = {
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
        """Calculate comprehensive metrics for agentic approach"""
        print("📊 Calculating metrics...")
        
        if not self.results:
            print("❌ No results to analyze")
            return
        
        # Basic metrics
        total_queries = len(self.results)
        successful_queries = sum(1 for r in self.results.values() if 'error' not in r)
        total_found = sum(r.get('found_count', 0) for r in self.results.values())
        total_expected = sum(r.get('expected_count', 0) for r in self.results.values())
        total_time = sum(r.get('execution_time', 0) for r in self.results.values())
        
        # Precision and recall
        total_relevant_found = 0
        for query, result in self.results.items():
            if 'error' not in result:
                found_ids = set(result.get('found_ids', []))
                expected_ids = set(result.get('expected_ids', []))
                relevant_found = len(found_ids.intersection(expected_ids))
                total_relevant_found += relevant_found
        
        precision = total_relevant_found / total_found if total_found > 0 else 0
        recall = total_relevant_found / total_expected if total_expected > 0 else 0
        f1_score = 2 * (precision * recall) / (precision + recall) if (precision + recall) > 0 else 0
        
        self.metrics = {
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
    
    def save_results(self):
        """Save results to JSON file"""
        print("💾 Saving results...")
        
        # Save simplified mapping: query -> [ids]
        simplified = {
            query: (data.get('found_ids') or [])
            for query, data in self.results.items()
        }
        filename = "results_agentic.json"
        with open(filename, 'w') as f:
            json.dump(simplified, f, indent=2)
        print(f"  ✅ Saved {filename} (query -> ids)")
    
    def create_visualizations(self):
        """Create visualizations for agentic approach"""
        print("📈 Creating visualizations...")
        
        # Set up plotting style
        plt.style.use('default')
        sns.set_palette("husl")
        
        # 1. Performance Metrics
        self.plot_performance_metrics()
        
        # 2. Execution Time Distribution
        self.plot_execution_times()
        
        # 3. Success Rate Analysis
        self.plot_success_analysis()
        
        # 4. F1 Score Distribution
        self.plot_f1_distribution()
        
        print(f"  ✅ Created visualizations in {self.plots_dir}/")
    
    def plot_performance_metrics(self):
        """Plot performance metrics"""
        metrics = ['precision', 'recall', 'f1_score']
        values = [self.metrics[metric] for metric in metrics]
        
        fig, ax = plt.subplots(figsize=(10, 6))
        
        bars = ax.bar(metrics, values, color=['#FF6B6B', '#4ECDC4', '#45B7D1'], alpha=0.7)
        ax.set_title('Agentic Approach Performance Metrics')
        ax.set_ylabel('Score')
        ax.set_ylim(0, 1)
        ax.grid(axis='y', alpha=0.3)
        
        # Add value labels on bars
        for bar, value in zip(bars, values):
            ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01,
                    f'{value:.3f}', ha='center', va='bottom', fontweight='bold')
        
        plt.tight_layout()
        plt.savefig(os.path.join(self.plots_dir, 'agentic_performance_metrics.png'), dpi=300, bbox_inches='tight')
        plt.close()
    
    def plot_execution_times(self):
        """Plot execution time distribution"""
        execution_times = [r.get('execution_time', 0) for r in self.results.values() if 'error' not in r]
        
        fig, ax = plt.subplots(figsize=(10, 6))
        
        ax.hist(execution_times, bins=20, alpha=0.7, color='skyblue', edgecolor='black')
        ax.set_title('Execution Time Distribution')
        ax.set_xlabel('Time (seconds)')
        ax.set_ylabel('Frequency')
        ax.grid(axis='y', alpha=0.3)
        
        # Add statistics
        mean_time = np.mean(execution_times)
        median_time = np.median(execution_times)
        ax.axvline(mean_time, color='red', linestyle='--', label=f'Mean: {mean_time:.3f}s')
        ax.axvline(median_time, color='green', linestyle='--', label=f'Median: {median_time:.3f}s')
        ax.legend()
        
        plt.tight_layout()
        plt.savefig(os.path.join(self.plots_dir, 'agentic_execution_times.png'), dpi=300, bbox_inches='tight')
        plt.close()
    
    def plot_success_analysis(self):
        """Plot success rate analysis"""
        successful = self.metrics['successful_queries']
        failed = self.metrics['total_queries'] - successful
        
        fig, ax = plt.subplots(figsize=(8, 8))
        
        labels = ['Successful', 'Failed']
        sizes = [successful, failed]
        colors = ['#4ECDC4', '#FF6B6B']
        
        wedges, texts, autotexts = ax.pie(sizes, labels=labels, colors=colors, autopct='%1.1f%%', startangle=90)
        ax.set_title('Query Success Rate')
        
        plt.tight_layout()
        plt.savefig(os.path.join(self.plots_dir, 'agentic_success_rate.png'), dpi=300, bbox_inches='tight')
        plt.close()
    
    def plot_f1_distribution(self):
        """Plot F1 score distribution"""
        f1_scores = []
        
        for query, result in self.results.items():
            if 'error' not in result:
                found_ids = set(result.get('found_ids', []))
                expected_ids = set(result.get('expected_ids', []))
                
                if len(found_ids) > 0 and len(expected_ids) > 0:
                    precision = len(found_ids.intersection(expected_ids)) / len(found_ids)
                    recall = len(found_ids.intersection(expected_ids)) / len(expected_ids)
                    f1 = 2 * (precision * recall) / (precision + recall) if (precision + recall) > 0 else 0
                    
                    f1_scores.append(f1)
        
        if not f1_scores:
            print("  ⚠️  No F1 scores to plot")
            return
        
        fig, ax = plt.subplots(figsize=(10, 6))
        
        ax.hist(f1_scores, bins=15, alpha=0.7, color='lightcoral', edgecolor='black')
        ax.set_title('F1 Score Distribution')
        ax.set_xlabel('F1 Score')
        ax.set_ylabel('Frequency')
        ax.grid(axis='y', alpha=0.3)
        
        # Add statistics
        mean_f1 = np.mean(f1_scores)
        median_f1 = np.median(f1_scores)
        ax.axvline(mean_f1, color='red', linestyle='--', label=f'Mean: {mean_f1:.3f}')
        ax.axvline(median_f1, color='green', linestyle='--', label=f'Median: {median_f1:.3f}')
        ax.legend()
        
        plt.tight_layout()
        plt.savefig(os.path.join(self.plots_dir, 'agentic_f1_distribution.png'), dpi=300, bbox_inches='tight')
        plt.close()
    
    def generate_summary_report(self):
        """Generate a summary report"""
        print("📋 Generating summary report...")
        
        report = []
        report.append("=" * 60)
        report.append("AGENTIC APPROACH TEST RESULTS")
        report.append("=" * 60)
        report.append("")
        
        # Summary
        report.append("📊 SUMMARY:")
        report.append(f"   Total test queries: {self.metrics['total_queries']}")
        report.append(f"   Successful queries: {self.metrics['successful_queries']}")
        report.append(f"   Success rate: {self.metrics['success_rate']:.1%}")
        report.append(f"   Precision: {self.metrics['precision']:.3f}")
        report.append(f"   Recall: {self.metrics['recall']:.3f}")
        report.append(f"   F1 Score: {self.metrics['f1_score']:.3f}")
        report.append(f"   Average execution time: {self.metrics['avg_execution_time']:.3f}s")
        report.append(f"   Total execution time: {self.metrics['total_execution_time']:.1f}s")
        report.append("")
        
        # Top performing queries
        report.append("🏆 TOP PERFORMING QUERIES:")
        query_performance = []
        for query, result in self.results.items():
            if 'error' not in result:
                found_ids = set(result.get('found_ids', []))
                expected_ids = set(result.get('expected_ids', []))
                
                if len(found_ids) > 0 and len(expected_ids) > 0:
                    precision = len(found_ids.intersection(expected_ids)) / len(found_ids)
                    recall = len(found_ids.intersection(expected_ids)) / len(expected_ids)
                    f1 = 2 * (precision * recall) / (precision + recall) if (precision + recall) > 0 else 0
                    
                    query_performance.append((query, f1, precision, recall))
        
        # Sort by F1 score
        query_performance.sort(key=lambda x: x[1], reverse=True)
        
        for i, (query, f1, precision, recall) in enumerate(query_performance[:5]):
            report.append(f"   {i+1}. {query[:50]}...")
            report.append(f"      F1: {f1:.3f}, Precision: {precision:.3f}, Recall: {recall:.3f}")
        
        report.append("")
        report.append("📁 OUTPUT FILES:")
        report.append("   - results_agentic.json: Agentic approach results")
        report.append("   - agentic_test_report.txt: This report")
        report.append("   - plots/: Visualization plots")
        report.append("")
        report.append("=" * 60)
        
        # Save report
        with open("agentic_test_report.txt", 'w') as f:
            f.write('\n'.join(report))
        
        # Print report
        print('\n'.join(report))
    
    def run_test(self):
        """Run the agentic test and generate analysis"""
        print("🚀 Starting Agentic Test")
        print("=" * 50)
        
        # Test database connection
        if not self.test_database_connection():
            print("❌ Cannot proceed without database connection")
            return
        
        # Run agentic approach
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
        print("🎉 Agentic Test completed!")
        print(f"📊 Check the generated files and {self.plots_dir}/ for results")


def main():
    """Main function"""
    tester = AgenticTester()
    tester.run_test()


if __name__ == "__main__":
    main()
