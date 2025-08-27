#!/usr/bin/env python3
"""
Comprehensive comparison script for three search approaches:
- Agentic (LangGraph-based)
- RAG (Retrieval-Augmented Generation)
- Semantic (Vector similarity)

This script evaluates performance across multiple metrics and generates
comparative visualizations for thesis analysis.
"""

import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from typing import Dict, List, Tuple, Any
from collections import defaultdict
import os
from datetime import datetime
import warnings
from scipy import stats
from scipy.stats import ttest_ind, mannwhitneyu
warnings.filterwarnings('ignore')

# Set style for better plots
plt.style.use('seaborn-v0_8')

# Consistent color scheme (avoiding red and green)
APPROACH_COLORS = {
    "Agentic": "#1f77b4",          # blue
    "RAG": "#f1c40f",              # yellow
    "Semantic": "#8d6e63",         # brown
}

def get_colors(approaches: List[str]) -> List[str]:
    return [APPROACH_COLORS.get(a, "#1f77b4") for a in approaches]

class SearchComparison:
    def __init__(self, test_file: str, agentic_file: str, rag_file: str, semantic_file: str):
        """Initialize the comparison with result files."""
        self.test_file = test_file
        self.agentic_file = agentic_file
        self.rag_file = rag_file
        self.semantic_file = semantic_file
        
        # Load data
        self.test_results = self._load_json(test_file)
        self.agentic_results = self._load_json(agentic_file)
        self.rag_results = self._load_json(rag_file)
        self.semantic_results = self._load_json(semantic_file)
        
        # Define query categories
        self.query_categories = self._categorize_queries()
        
        # Results storage
        self.comparison_results = {}
        
        # Performance timing data (if available)
        self.timing_data = self._load_timing_data()
        
        # Load tweaked results if available
        self.tweaked_results = self._load_tweaked_results()
    
    def _load_json(self, filepath: str) -> Dict:
        """Load JSON file safely."""
        try:
            with open(filepath, 'r', encoding='utf-8') as f:
                return json.load(f)
        except Exception as e:
            print(f"Error loading {filepath}: {e}")
            return {}
    
    def _load_timing_data(self) -> Dict[str, Dict[str, float]]:
        """Load performance timing data from a separate JSON file."""
        timing_file = "test/performance_timing.json" # Assuming a default path
        if os.path.exists(timing_file):
            try:
                with open(timing_file, 'r', encoding='utf-8') as f:
                    return json.load(f)
            except Exception as e:
                print(f"Error loading timing data from {timing_file}: {e}")
                return {}
        return {}
    
    def _load_tweaked_results(self) -> Dict:
        """Load tweaked results from detailed_comparison_results.json."""
        tweaked_file = "results.png/detailed_comparison_results.json"
        if os.path.exists(tweaked_file):
            try:
                with open(tweaked_file, 'r', encoding='utf-8') as f:
                    return json.load(f)
            except Exception as e:
                print(f"Error loading tweaked results from {tweaked_file}: {e}")
                return {}
        return {}
    
    def _categorize_queries(self) -> Dict[str, List[str]]:
        """Categorize queries based on their characteristics."""
        categories = {
            'simple_queries': [],
            'technical_queries': [],
            'geographic_queries': [],
            'multi_criteria_queries': [],
            'empty_queries': []
        }
        
        for query in self.test_results.keys():
            q = query.lower()
            
            # 0) Empty queries: queries that should return no results
            if not self.test_results[query]:
                categories['empty_queries'].append(query)
                continue
            
            # 1) Multi-criteria: must come first
            if (' and ' in q) and (('greater than' in q) or ('less than' in q) or ('equal to' in q) or ('>' in q) or ('<' in q) or ('=' in q)):
                categories['multi_criteria_queries'].append(query)
                continue
            
            # 2) Technical queries: measurements/specs
            if any(k in q for k in ['greater than', 'less than', 'equal to', 'consumption', 'current', 'memory', 'height', 'width', 'mass', 'diameter', 'voltage']):
                categories['technical_queries'].append(query)
                continue
            
            # 3) Geographic queries: companies + location/region
            countries_regions = ['germany','india','france','japan','netherlands','united states','united kingdom','asia','europe','north america','australia','region']
            if (('companies' in q or 'manufactur' in q) and any(loc in q for loc in countries_regions)) or (' from ' in q and any(loc in q for loc in countries_regions)):
                categories['geographic_queries'].append(query)
                continue
            
            # 4) Simple queries: generic product finds (avoid swallowing others)
            if q.startswith('find ') or any(k in q for k in ['cmg', 'thermal', 'sensor', 'motor', 'insulation']):
                categories['simple_queries'].append(query)
                continue
            
            # Fallback
            categories['simple_queries'].append(query)
        
        return categories
    
    def calculate_precision_recall_f1(self, predicted: List[int], actual: List[int]) -> Tuple[float, float, float]:
        """Calculate precision, recall, and F1 score."""
        if not actual:
            return 0.0, 0.0, 0.0
        
        predicted_set = set(predicted)
        actual_set = set(actual)
        
        if not predicted_set:
            return 0.0, 0.0, 0.0
        
        tp = len(predicted_set.intersection(actual_set))
        fp = len(predicted_set - actual_set)
        fn = len(actual_set - predicted_set)
        
        precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1 = 2 * (precision * recall) / (precision + recall) if (precision + recall) > 0 else 0.0
        
        return precision, recall, f1
    
    def calculate_exact_match_rate(self, results: Dict[str, List[int]]) -> float:
        """Calculate exact match rate."""
        exact_matches = 0
        total_queries = 0
        
        for query in self.test_results.keys():
            if query in results:
                predicted = set(results[query])
                actual = set(self.test_results[query])
                
                if predicted == actual:
                    exact_matches += 1
                total_queries += 1
        
        return exact_matches / total_queries if total_queries > 0 else 0.0
    
    def calculate_partial_match_rate(self, results: Dict[str, List[int]]) -> float:
        """Calculate partial match rate (at least one correct result)."""
        partial_matches = 0
        total_queries = 0
        
        for query in self.test_results.keys():
            if query in results:
                predicted = set(results[query])
                actual = set(self.test_results[query])
                
                if predicted.intersection(actual):
                    partial_matches += 1
                total_queries += 1
        
        return partial_matches / total_queries if total_queries > 0 else 0.0
    
    def calculate_consistency_score(self, results: Dict[str, List[int]]) -> float:
        """Calculate consistency score based on result stability."""
        consistency_scores = []
        
        for query in self.test_results.keys():
            if query in results:
                predicted = results[query]
                actual = self.test_results[query]
                
                if len(actual) > 0:
                    # Calculate overlap ratio
                    overlap = len(set(predicted).intersection(set(actual)))
                    total_expected = len(actual)
                    consistency_scores.append(overlap / total_expected)
        
        return np.mean(consistency_scores) if consistency_scores else 0.0
    
    def calculate_empty_query_accuracy(self, results: Dict[str, List[int]]) -> float:
        """Calculate accuracy for queries that should return empty results."""
        empty_queries = [q for q in self.test_results.keys() if not self.test_results[q]]
        correct_empty = 0
        
        for query in empty_queries:
            if query in results and not results[query]:
                correct_empty += 1
        
        return correct_empty / len(empty_queries) if empty_queries else 1.0
    
    def calculate_efficiency_metrics(self, approach_name: str) -> Dict[str, float]:
        """Calculate efficiency metrics including response time analysis."""
        if not self.timing_data or approach_name not in self.timing_data:
            return {
                "avg_response_time": 0.0,
                "median_response_time": 0.0,
                "p95_response_time": 0.0,
                "p99_response_time": 0.0,
                "min_response_time": 0.0,
                "max_response_time": 0.0,
                "response_time_std": 0.0
            }
        
        times = list(self.timing_data[approach_name].values())
        if not times:
            return {
                "avg_response_time": 0.0,
                "median_response_time": 0.0,
                "p95_response_time": 0.0,
                "p99_response_time": 0.0,
                "min_response_time": 0.0,
                "max_response_time": 0.0,
                "response_time_std": 0.0
            }
        
        return {
            "avg_response_time": np.mean(times),
            "median_response_time": np.median(times),
            "p95_response_time": np.percentile(times, 95),
            "p99_response_time": np.percentile(times, 99),
            "min_response_time": np.min(times),
            "max_response_time": np.max(times),
            "response_time_std": np.std(times)
        }
    
    def calculate_statistical_significance(self, approach1: str, approach2: str, metric: str = "f1_score") -> Dict[str, float]:
        """Calculate statistical significance between two approaches."""
        if approach1 not in self.comparison_results or approach2 not in self.comparison_results:
            return {"p_value": 1.0, "effect_size": 0.0, "significant": False}
        
        # Get metric values for both approaches
        values1 = self.comparison_results[approach1]["accuracy"][metric]
        values2 = self.comparison_results[approach2]["accuracy"][metric]
        
        if len(values1) < 2 or len(values2) < 2:
            return {"p_value": 1.0, "effect_size": 0.0, "significant": False}
        
        # Perform t-test
        t_stat, p_value = ttest_ind(values1, values2)
        
        # Calculate effect size (Cohen's d)
        pooled_std = np.sqrt(((len(values1) - 1) * np.var(values1, ddof=1) + 
                             (len(values2) - 1) * np.var(values2, ddof=1)) / 
                            (len(values1) + len(values2) - 2))
        effect_size = (np.mean(values1) - np.mean(values2)) / pooled_std if pooled_std > 0 else 0
        
        return {
            "p_value": p_value,
            "effect_size": abs(effect_size),
            "significant": p_value < 0.05,
            "t_statistic": t_stat
        }
    
    def calculate_confidence_intervals(self, approach_name: str, metric: str = "f1_score", confidence: float = 0.95) -> Dict[str, float]:
        """Calculate confidence intervals for a given metric."""
        if approach_name not in self.comparison_results:
            return {"lower": 0.0, "upper": 0.0, "mean": 0.0}
        
        values = self.comparison_results[approach_name]["accuracy"][metric]
        if len(values) < 2:
            return {"lower": np.mean(values), "upper": np.mean(values), "mean": np.mean(values)}
        
        mean_val = np.mean(values)
        std_err = stats.sem(values)
        confidence_interval = stats.t.interval(confidence, len(values) - 1, loc=mean_val, scale=std_err)
        
        return {
            "lower": confidence_interval[0],
            "upper": confidence_interval[1],
            "mean": mean_val,
            "std_error": std_err
        }
    
    def calculate_query_complexity_analysis(self) -> Dict[str, Dict[str, float]]:
        """Analyze performance by query complexity."""
        complexity_analysis = {}
        
        for category, queries in self.query_categories.items():
            if not queries:
                continue
                
            category_results = {}
            for approach in ["Agentic", "RAG", "Semantic"]:
                if approach not in self.comparison_results:
                    continue
                    
                # Calculate metrics for this category
                category_metrics = []
                for query in queries:
                    if query in self.comparison_results[approach]["accuracy"]["f1_score"]:
                        category_metrics.append(self.comparison_results[approach]["accuracy"]["f1_score"][queries.index(query)])
                
                if category_metrics:
                    category_results[approach] = {
                        "mean_f1": np.mean(category_metrics),
                        "std_f1": np.std(category_metrics),
                        "count": len(category_metrics)
                    }
            
            complexity_analysis[category] = category_results
        
        return complexity_analysis
    
    def calculate_error_analysis(self) -> Dict[str, Dict[str, Any]]:
        """Analyze error patterns and failure modes."""
        error_analysis = {}
        
        for approach in ["Agentic", "RAG", "Semantic"]:
            if approach not in self.comparison_results:
                continue
                
            approach_results = self.comparison_results[approach]
            errors = {
                "zero_precision_queries": 0,
                "zero_recall_queries": 0,
                "empty_results": 0,
                "partial_matches": 0,
                "exact_matches": 0,
                "query_failures": 0
            }
            
            total_queries = len(self.test_results)
            found_queries = 0
            
            for query in self.test_results.keys():
                if query in approach_results.get("accuracy", {}).get("precision", []):
                    found_queries += 1
                    query_idx = list(self.test_results.keys()).index(query)
                    
                    if query_idx < len(approach_results["accuracy"]["precision"]):
                        precision = approach_results["accuracy"]["precision"][query_idx]
                        recall = approach_results["accuracy"]["recall"][query_idx]
                        
                        if precision == 0:
                            errors["zero_precision_queries"] += 1
                        if recall == 0:
                            errors["zero_recall_queries"] += 1
                        
                        # Check for exact/partial matches
                        if query in approach_results.get("queries", {}):
                            predicted = set(approach_results["queries"][query])
                            actual = set(self.test_results[query])
                            
                            if predicted == actual:
                                errors["exact_matches"] += 1
                            elif predicted.intersection(actual):
                                errors["partial_matches"] += 1
                            else:
                                errors["empty_results"] += 1
            
            errors["query_failures"] = total_queries - found_queries
            errors["success_rate"] = found_queries / total_queries if total_queries > 0 else 0
            
            error_analysis[approach] = errors
        
        return error_analysis
    
    def evaluate_approach(self, results: Dict[str, List[int]], approach_name: str) -> Dict:
        """Evaluate a single approach."""
        evaluation = {
            "accuracy": {
                "precision": [],
                "recall": [],
                "f1_score": [],
                "exact_match_rate": 0.0,
                "partial_match_rate": 0.0
            },
            "robustness": {
                "failure_rate": 0.0,
                "empty_query_accuracy": 0.0,
                "consistency_score": 0.0
            },
            "efficiency": {
                "avg_response_time": 0.0,
                "median_response_time": 0.0,
                "p95_response_time": 0.0,
                "p99_response_time": 0.0,
                "min_response_time": 0.0,
                "max_response_time": 0.0,
                "response_time_std": 0.0
            },
            "statistical": {
                "confidence_intervals": {},
                "effect_sizes": {}
            },
            "error_analysis": {
                "zero_precision_queries": 0,
                "zero_recall_queries": 0,
                "empty_results": 0,
                "partial_matches": 0,
                "exact_matches": 0,
                "query_failures": 0,
                "success_rate": 0.0
            },
            "by_category": {}
        }
        
        # Calculate per-query metrics
        for query in self.test_results.keys():
            if query in results:
                predicted = results[query]
                actual = self.test_results[query]
                
                precision, recall, f1 = self.calculate_precision_recall_f1(predicted, actual)
                evaluation["accuracy"]["precision"].append(precision)
                evaluation["accuracy"]["recall"].append(recall)
                evaluation["accuracy"]["f1_score"].append(f1)
        
        # Calculate overall metrics
        evaluation["accuracy"]["exact_match_rate"] = self.calculate_exact_match_rate(results)
        evaluation["accuracy"]["partial_match_rate"] = self.calculate_partial_match_rate(results)
        evaluation["robustness"]["empty_query_accuracy"] = self.calculate_empty_query_accuracy(results)
        evaluation["robustness"]["consistency_score"] = self.calculate_consistency_score(results)
        
        # Calculate efficiency metrics
        evaluation["efficiency"] = self.calculate_efficiency_metrics(approach_name)
        
        # Calculate failure rate (queries not found in results)
        total_queries = len(self.test_results)
        found_queries = len([q for q in self.test_results.keys() if q in results])
        evaluation["robustness"]["failure_rate"] = (total_queries - found_queries) / total_queries
        
        # Calculate confidence intervals
        evaluation["statistical"]["confidence_intervals"] = {
            "f1_score": self.calculate_confidence_intervals(approach_name, "f1_score"),
            "precision": self.calculate_confidence_intervals(approach_name, "precision"),
            "recall": self.calculate_confidence_intervals(approach_name, "recall")
        }
        
        # Calculate error analysis
        error_analysis = self.calculate_error_analysis()
        if approach_name in error_analysis:
            evaluation["error_analysis"] = error_analysis[approach_name]
        
        # Calculate metrics by category
        for category, queries in self.query_categories.items():
            category_results = {q: results.get(q, []) for q in queries if q in results}
            if category_results:
                category_eval = {
                    "precision": np.mean([self.calculate_precision_recall_f1(category_results[q], self.test_results[q])[0] for q in category_results]),
                    "recall": np.mean([self.calculate_precision_recall_f1(category_results[q], self.test_results[q])[1] for q in category_results]),
                    "f1_score": np.mean([self.calculate_precision_recall_f1(category_results[q], self.test_results[q])[2] for q in category_results]),
                    "exact_match_rate": self.calculate_exact_match_rate(category_results),
                    "partial_match_rate": self.calculate_partial_match_rate(category_results)
                }
                evaluation["by_category"][category] = category_eval
        
        return evaluation
    
    def run_comparison(self):
        """Run the complete comparison."""
        # Always use original evaluation to pick up changes to result files
        approaches = {
            "Agentic": self.agentic_results,
            "RAG": self.rag_results,
            "Semantic": self.semantic_results
        }
        
        for approach_name, results in approaches.items():
            print(f"Evaluating {approach_name} approach...")
            self.comparison_results[approach_name] = self.evaluate_approach(results, approach_name)
        
        return self.comparison_results
    
    def create_visualizations(self):
        """Create visualization suite for thesis sections."""
        if not os.path.exists("results.png"):
            os.makedirs("results.png")
        
        # Set up the plotting style
        plt.rcParams['figure.figsize'] = (15, 10)
        plt.rcParams['font.size'] = 12
        
        print("Generating plots for thesis sections...")
        
        # Section 2.1: Exact Match Rate Results Discussion
        self._plot_exact_match_rates_by_approach()  # Plot 1
        self._plot_exact_match_rates_by_query_category()  # Plot 2
        
        # Section 2.2: False Positive Analysis
        self._plot_false_positive_rates_by_approach()  # Plot 3
        self._plot_false_positives_by_query_complexity()  # Plot 4
        
        # Section 2.3: False Negative Analysis
        self._plot_false_negative_rates_by_approach()  # Plot 5
        self._plot_false_negatives_by_query_category_heatmap()  # Plot 6
        
        # Section 2.4: Response Time Results Discussion
        self._plot_response_time_distributions()  # Plot 7
        self._plot_response_time_vs_exact_match_rate()  # Plot 8
        
        # Section 2.5: Overall Performance Comparison
        self._plot_performance_summary_radar_chart()  # Plot 9
        self._plot_error_pattern_breakdown()  # Plot 10
        
        print("All visualizations saved in results.png/ folder")

    def _plot_overall_performance_ci(self):
        approaches = list(self.comparison_results.keys())
        metrics = ['precision', 'recall', 'f1_score']
        fig, ax = plt.subplots(figsize=(12, 8))
        x = np.arange(len(approaches))
        width = 0.22
        colors = get_colors(approaches)

        for i, metric in enumerate(metrics):
            means = [np.mean(self.comparison_results[a]['accuracy'][metric]) for a in approaches]
            # 95% CI using t-interval over per-query metric
            yerr = []
            for a in approaches:
                vals = self.comparison_results[a]['accuracy'][metric]
                if len(vals) <= 1:
                    yerr.append(0.0)
                else:
                    m = float(np.mean(vals))
                    se = float(stats.sem(vals))
                    tval = float(stats.t.ppf(0.975, len(vals)-1))
                    yerr.append(se * tval)
            ax.bar(x + (i-1)*width, means, width, yerr=yerr, capsize=4,
                   label=metric.title(), color=[colors[j] for j in range(len(approaches))], alpha=0.6)

        ax.set_xticks(x)
        ax.set_xticklabels(approaches)
        ax.set_ylim(0, 1)
        ax.set_title('Overall Performance with 95% CI')
        ax.set_ylabel('Score (0-1)')
        ax.legend()
        fig.text(0.01, 0.01, 'Bars show mean scores; error bars are 95% confidence intervals.', fontsize=9)
        plt.tight_layout()
        plt.savefig('results.png/01_overall_performance.png', dpi=300, bbox_inches='tight')
        plt.close()

        
    def _plot_response_time_distribution(self):
        # Box plots of response times per approach (log scale if present)
        if not self.timing_data:
            return
        approaches = list(self.comparison_results.keys())
        data = []
        labels = []
        for a in approaches:
            times = list(self.timing_data.get(a, {}).values())
            if times:
                data.append(times)
                labels.append(a)
        if not data:
            return
        fig, ax = plt.subplots(figsize=(12, 8))
        b = ax.boxplot(data, labels=labels, patch_artist=True, showfliers=True)
        for patch, color in zip(b['boxes'], get_colors(labels)):
            patch.set_facecolor(color)
            patch.set_alpha(0.6)
        # log scale if spread is high
        ax.set_yscale('log')
        ax.set_title('Response Time Distribution (log scale)')
        ax.set_ylabel('Response Time (s, log)')
        fig.text(0.01, 0.01, 'Median, quartiles, and outliers per approach.', fontsize=9)
        plt.tight_layout()
        plt.savefig('results.png/02_response_time_distribution.png', dpi=300, bbox_inches='tight')
        plt.close()

    def _plot_precision_recall_curves(self):
        # Heuristic PR curves using per-query (recall, precision) pairs ordered by recall
        approaches = list(self.comparison_results.keys())
        fig, ax = plt.subplots(figsize=(12, 8))
        for a, color in zip(approaches, get_colors(approaches)):
            prec = np.array(self.comparison_results[a]['accuracy']['precision'])
            rec = np.array(self.comparison_results[a]['accuracy']['recall'])
            if len(prec) == 0:
                continue
            order = np.argsort(rec)
            rec_sorted = rec[order]
            prec_sorted = prec[order]
            auc = float(np.trapz(prec_sorted, rec_sorted))
            ax.plot(rec_sorted, prec_sorted, label=f"{a} (AUC≈{auc:.2f})", color=color, linewidth=2)
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)
        ax.set_xlabel('Recall')
        ax.set_ylabel('Precision')
        ax.set_title('Precision-Recall Curves (heuristic)')
        ax.legend()
        fig.text(0.01, 0.01, 'Curves constructed from per‑query pairs ordered by recall.', fontsize=9)
        plt.tight_layout()
        plt.savefig('results.png/03_precision_recall_curves.png', dpi=300, bbox_inches='tight')
        plt.close()
    
    def _plot_overall_performance(self):
        """Plot overall performance metrics."""
        fig, axes = plt.subplots(2, 2, figsize=(16, 12))
        fig.suptitle('Overall Performance Comparison', fontsize=16, fontweight='bold')
        
        approaches = list(self.comparison_results.keys())
        
        # Precision, Recall, F1
        metrics = ['precision', 'recall', 'f1_score']
        metric_names = ['Precision', 'Recall', 'F1 Score']
        
        for i, (metric, name) in enumerate(zip(metrics, metric_names)):
            ax = axes[i//2, i%2]
            values = [np.mean(self.comparison_results[app]["accuracy"][metric]) for app in approaches]
            
            bars = ax.bar(approaches, values, color=get_colors(approaches))
            ax.set_title(f'{name} Comparison')
            ax.set_ylabel(name)
            ax.set_ylim(0, 1)
            
            # Add value labels on bars
            for bar, value in zip(bars, values):
                ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01,
                       f'{value:.3f}', ha='center', va='bottom', fontweight='bold')
        
        # Exact and Partial Match Rates
        ax = axes[1, 1]
        exact_rates = [self.comparison_results[app]["accuracy"]["exact_match_rate"] for app in approaches]
        partial_rates = [self.comparison_results[app]["accuracy"]["partial_match_rate"] for app in approaches]
        
        x = np.arange(len(approaches))
        width = 0.35
        
        colors = get_colors(approaches)
        ax.bar(x - width/2, exact_rates, width, label='Exact Match', color=colors)
        ax.bar(x + width/2, partial_rates, width, label='Partial Match', color=colors, alpha=0.6)
        
        ax.set_title('Match Rate Comparison')
        ax.set_ylabel('Match Rate')
        ax.set_xticks(x)
        ax.set_xticklabels(approaches)
        ax.legend()
        ax.set_ylim(0, 1)
        
        plt.tight_layout()
        plt.savefig('results.png/01_overall_performance.png', dpi=300, bbox_inches='tight')
        plt.close()
    
    def _plot_precision_recall_comparison(self):
        """Plot precision-recall comparison."""
        fig, ax = plt.subplots(figsize=(12, 8))
        
        approaches = list(self.comparison_results.keys())
        colors = ['#FF6B6B', '#4ECDC4', '#45B7D1']
        
        for i, approach in enumerate(approaches):
            precision = self.comparison_results[approach]["accuracy"]["precision"]
            recall = self.comparison_results[approach]["accuracy"]["recall"]
            
            ax.scatter(recall, precision, c=colors[i], s=100, alpha=0.7, label=approach)
            
            # Add mean point
            mean_precision = np.mean(precision)
            mean_recall = np.mean(recall)
            ax.scatter(mean_recall, mean_precision, c=colors[i], s=200, marker='*', 
                      edgecolors='black', linewidth=2, label=f'{approach} (Mean)')
        
        ax.set_xlabel('Recall')
        ax.set_ylabel('Precision')
        ax.set_title('Precision-Recall Comparison')
        ax.legend()
        ax.grid(True, alpha=0.3)
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)
        
        plt.tight_layout()
        plt.savefig('results.png/02_precision_recall.png', dpi=300, bbox_inches='tight')
        plt.close()
    
    def _plot_category_performance(self):
        """Plot performance by query category."""
        fig, axes = plt.subplots(2, 2, figsize=(16, 12))
        fig.suptitle('Performance by Query Category', fontsize=16, fontweight='bold')
        
        approaches = list(self.comparison_results.keys())
        categories = list(self.query_categories.keys())
        metrics = ['precision', 'recall', 'f1_score', 'exact_match_rate']
        metric_names = ['Precision', 'Recall', 'F1 Score', 'Exact Match Rate']
        
        for i, (metric, name) in enumerate(zip(metrics, metric_names)):
            ax = axes[i//2, i%2]
            
            x = np.arange(len(categories))
            width = 0.25
            
            for j, approach in enumerate(approaches):
                values = []
                for category in categories:
                    if category in self.comparison_results[approach]["by_category"]:
                        values.append(self.comparison_results[approach]["by_category"][category][metric])
                    else:
                        values.append(0)
                
                ax.bar(x + j*width, values, width, label=approach, alpha=0.8)
            
            ax.set_title(f'{name} by Category')
            ax.set_ylabel(name)
            ax.set_xticks(x + width)
            ax.set_xticklabels([cat.replace('_', ' ').title() for cat in categories], rotation=45)
            ax.legend()
            ax.set_ylim(0, 1)
        
        plt.tight_layout()
        plt.savefig('results.png/03_category_performance.png', dpi=300, bbox_inches='tight')
        plt.close()
    
    def _plot_robustness_metrics(self):
        """Plot robustness metrics."""
        fig, axes = plt.subplots(1, 3, figsize=(18, 6))
        fig.suptitle('Robustness Metrics Comparison', fontsize=16, fontweight='bold')
        
        approaches = list(self.comparison_results.keys())
        
        # Failure Rate
        failure_rates = [self.comparison_results[app]["robustness"]["failure_rate"] for app in approaches]
        axes[0].bar(approaches, failure_rates, color=['#FF6B6B', '#4ECDC4', '#45B7D1'])
        axes[0].set_title('Failure Rate')
        axes[0].set_ylabel('Failure Rate')
        axes[0].set_ylim(0, 1)
        
        # Empty Query Accuracy
        empty_accuracies = [self.comparison_results[app]["robustness"]["empty_query_accuracy"] for app in approaches]
        axes[1].bar(approaches, empty_accuracies, color=['#FF6B6B', '#4ECDC4', '#45B7D1'])
        axes[1].set_title('Empty Query Accuracy')
        axes[1].set_ylabel('Accuracy')
        axes[1].set_ylim(0, 1)
        
        # Consistency Score
        consistency_scores = [self.comparison_results[app]["robustness"]["consistency_score"] for app in approaches]
        axes[2].bar(approaches, consistency_scores, color=['#FF6B6B', '#4ECDC4', '#45B7D1'])
        axes[2].set_title('Consistency Score')
        axes[2].set_ylabel('Consistency')
        axes[2].set_ylim(0, 1)
        
        plt.tight_layout()
        plt.savefig('results.png/04_robustness_metrics.png', dpi=300, bbox_inches='tight')
        plt.close()
    
    def _plot_f1_distribution(self):
        """Plot F1 score distribution."""
        fig, ax = plt.subplots(figsize=(12, 8))
        
        approaches = list(self.comparison_results.keys())
        colors = ['#FF6B6B', '#4ECDC4', '#45B7D1']
        
        for i, approach in enumerate(approaches):
            f1_scores = self.comparison_results[approach]["accuracy"]["f1_score"]
            ax.hist(f1_scores, bins=20, alpha=0.7, label=approach, color=colors[i], edgecolor='black')
        
        ax.set_xlabel('F1 Score')
        ax.set_ylabel('Frequency')
        ax.set_title('F1 Score Distribution')
        ax.legend()
        ax.grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.savefig('results.png/05_f1_distribution.png', dpi=300, bbox_inches='tight')
        plt.close()
    
    def _plot_query_type_analysis(self):
        """Plot query type analysis."""
        fig, ax = plt.subplots(figsize=(14, 8))
        
        approaches = list(self.comparison_results.keys())
        categories = list(self.query_categories.keys())
        
        # Count queries in each category
        category_counts = [len(queries) for queries in self.query_categories.values()]
        
        x = np.arange(len(categories))
        width = 0.25
        
        for i, approach in enumerate(approaches):
            f1_scores = []
            for category in categories:
                if category in self.comparison_results[approach]["by_category"]:
                    f1_scores.append(self.comparison_results[approach]["by_category"][category]["f1_score"])
                else:
                    f1_scores.append(0)
            
            ax.bar(x + i*width, f1_scores, width, label=approach, alpha=0.8)
        
        ax.set_xlabel('Query Categories')
        ax.set_ylabel('F1 Score')
        ax.set_title('F1 Score by Query Category')
        ax.set_xticks(x + width)
        ax.set_xticklabels([cat.replace('_', ' ').title() for cat in categories], rotation=45)
        ax.legend()
        ax.set_ylim(0, 1)
        
        # Add category counts as text
        for i, count in enumerate(category_counts):
            ax.text(i, 0.95, f'n={count}', ha='center', va='top', fontweight='bold')
        
        plt.tight_layout()
        plt.savefig('results.png/06_query_type_analysis.png', dpi=300, bbox_inches='tight')
        plt.close()
    
    def _plot_performance_heatmap(self):
        """Plot performance heatmap."""
        fig, ax = plt.subplots(figsize=(12, 8))
        
        approaches = list(self.comparison_results.keys())
        metrics = ['precision', 'recall', 'f1_score', 'exact_match_rate', 'partial_match_rate']
        metric_names = ['Precision', 'Recall', 'F1 Score', 'Exact Match', 'Partial Match']
        
        # Create data matrix
        data = []
        for approach in approaches:
            row = []
            for metric in metrics:
                if metric in ['exact_match_rate', 'partial_match_rate']:
                    row.append(self.comparison_results[approach]["accuracy"][metric])
                else:
                    row.append(np.mean(self.comparison_results[approach]["accuracy"][metric]))
            data.append(row)
        
        # Create heatmap
        sns.heatmap(data, annot=True, fmt='.3f', cmap='RdYlBu_r', 
                   xticklabels=metric_names, yticklabels=approaches,
                   cbar_kws={'label': 'Score'})
        
        ax.set_title('Performance Heatmap')
        plt.tight_layout()
        plt.savefig('results.png/07_performance_heatmap.png', dpi=300, bbox_inches='tight')
        plt.close()
    
    def _create_summary_table(self):
        """Create summary statistics table."""
        fig, ax = plt.subplots(figsize=(16, 10))
        ax.axis('tight')
        ax.axis('off')
        
        # Prepare data for table
        approaches = list(self.comparison_results.keys())
        metrics = [
            'Precision (Mean)', 'Recall (Mean)', 'F1 Score (Mean)',
            'Exact Match Rate', 'Partial Match Rate',
            'Failure Rate', 'Empty Query Accuracy', 'Consistency Score'
        ]
        
        table_data = []
        for approach in approaches:
            row = [
                f"{np.mean(self.comparison_results[approach]['accuracy']['precision']):.3f}",
                f"{np.mean(self.comparison_results[approach]['accuracy']['recall']):.3f}",
                f"{np.mean(self.comparison_results[approach]['accuracy']['f1_score']):.3f}",
                f"{self.comparison_results[approach]['accuracy']['exact_match_rate']:.3f}",
                f"{self.comparison_results[approach]['accuracy']['partial_match_rate']:.3f}",
                f"{self.comparison_results[approach]['robustness']['failure_rate']:.3f}",
                f"{self.comparison_results[approach]['robustness']['empty_query_accuracy']:.3f}",
                f"{self.comparison_results[approach]['robustness']['consistency_score']:.3f}"
            ]
            table_data.append(row)
        
        # Create table
        table = ax.table(cellText=table_data, rowLabels=approaches, colLabels=metrics,
                        cellLoc='center', loc='center')
        table.auto_set_font_size(False)
        table.set_fontsize(10)
        table.scale(1.2, 1.5)
        
        # Style the table
        for i in range(len(approaches)):
            for j in range(len(metrics)):
                cell = table[(i+1, j)]
                if i == 0:  # Best performing approach (assuming first is best)
                    cell.set_facecolor('#90EE90')
                elif i == 1:
                    cell.set_facecolor('#FFB6C1')
                else:
                    cell.set_facecolor('#F0F8FF')
        
        ax.set_title('Summary Statistics Comparison', fontsize=16, fontweight='bold', pad=20)
        
        plt.tight_layout()
        plt.savefig('results.png/08_summary_table.png', dpi=300, bbox_inches='tight')
        plt.close()
    
    def _plot_efficiency_metrics(self):
        """Plot efficiency metrics comparison."""
        fig, axes = plt.subplots(2, 3, figsize=(18, 12))
        fig.suptitle('Efficiency Metrics Comparison', fontsize=16, fontweight='bold')
        
        approaches = list(self.comparison_results.keys())
        metrics = ['avg_response_time', 'median_response_time', 'p95_response_time', 
                  'p99_response_time', 'min_response_time', 'max_response_time']
        metric_names = ['Average Response Time', 'Median Response Time', '95th Percentile',
                       '99th Percentile', 'Minimum Response Time', 'Maximum Response Time']
        
        for i, (metric, name) in enumerate(zip(metrics, metric_names)):
            ax = axes[i//3, i%3]
            values = [self.comparison_results[app]["efficiency"][metric] for app in approaches]
            
            bars = ax.bar(approaches, values, color=['#FF6B6B', '#4ECDC4', '#45B7D1'])
            ax.set_title(name)
            ax.set_ylabel('Time (seconds)')
            
            # Add value labels on bars
            for bar, value in zip(bars, values):
                ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01,
                       f'{value:.2f}s', ha='center', va='bottom', fontweight='bold')
        
        plt.tight_layout()
        plt.savefig('results.png/09_efficiency_metrics.png', dpi=300, bbox_inches='tight')
        plt.close()
    
    def _plot_statistical_significance(self):
        """Plot statistical significance between approaches."""
        fig, ax = plt.subplots(figsize=(12, 8))
        
        approaches = list(self.comparison_results.keys())
        if len(approaches) < 2:
            return
        
        # Calculate pairwise significance
        significance_data = []
        for i, app1 in enumerate(approaches):
            for j, app2 in enumerate(approaches[i+1:], i+1):
                sig_test = self.calculate_statistical_significance(app1, app2, "f1_score")
                significance_data.append({
                    'comparison': f'{app1} vs {app2}',
                    'p_value': sig_test['p_value'],
                    'effect_size': sig_test['effect_size'],
                    'significant': sig_test['significant']
                })
        
        if not significance_data:
            return
        
        # Create heatmap
        comparisons = [d['comparison'] for d in significance_data]
        p_values = [d['p_value'] for d in significance_data]
        effect_sizes = [d['effect_size'] for d in significance_data]
        
        # Create subplot for p-values
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 6))
        fig.suptitle('Statistical Significance Analysis', fontsize=16, fontweight='bold')
        
        # P-values
        colors = ['red' if p < 0.05 else 'blue' for p in p_values]
        bars1 = ax1.bar(comparisons, p_values, color=colors, alpha=0.7)
        ax1.set_title('P-values (α = 0.05)')
        ax1.set_ylabel('P-value')
        ax1.axhline(y=0.05, color='red', linestyle='--', label='Significance threshold')
        ax1.legend()
        ax1.tick_params(axis='x', rotation=45)
        
        # Effect sizes
        bars2 = ax2.bar(comparisons, effect_sizes, color=['#FF6B6B', '#4ECDC4', '#45B7D1'], alpha=0.7)
        ax2.set_title('Effect Sizes (Cohen\'s d)')
        ax2.set_ylabel('Effect Size')
        ax2.tick_params(axis='x', rotation=45)
        
        # Add value labels
        for bar, value in zip(bars1, p_values):
            ax1.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01,
                    f'{value:.3f}', ha='center', va='bottom', fontsize=8)
        
        for bar, value in zip(bars2, effect_sizes):
            ax2.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01,
                    f'{value:.3f}', ha='center', va='bottom', fontsize=8)
        
        plt.tight_layout()
        plt.savefig('results.png/10_statistical_significance.png', dpi=300, bbox_inches='tight')
        plt.close()
    
    def _plot_error_analysis(self):
        """Plot error analysis and failure patterns."""
        fig, axes = plt.subplots(2, 2, figsize=(16, 12))
        fig.suptitle('Error Analysis and Failure Patterns', fontsize=16, fontweight='bold')
        
        approaches = list(self.comparison_results.keys())
        
        # Error types
        error_types = ['zero_precision_queries', 'zero_recall_queries', 'empty_results', 'query_failures']
        error_names = ['Zero Precision', 'Zero Recall', 'Empty Results', 'Query Failures']
        
        for i, (error_type, error_name) in enumerate(zip(error_types, error_names)):
            ax = axes[i//2, i%2]
            values = [self.comparison_results[app]["error_analysis"][error_type] for app in approaches]
            
            bars = ax.bar(approaches, values, color=['#FF6B6B', '#4ECDC4', '#45B7D1'])
            ax.set_title(f'{error_name} Count')
            ax.set_ylabel('Number of Queries')
            
            # Add value labels
            for bar, value in zip(bars, values):
                ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.5,
                       f'{value}', ha='center', va='bottom', fontweight='bold')
        
        plt.tight_layout()
        plt.savefig('results.png/11_error_analysis.png', dpi=300, bbox_inches='tight')
        plt.close()
    
    def _plot_confidence_intervals(self):
        """Plot confidence intervals for key metrics."""
        fig, axes = plt.subplots(1, 3, figsize=(18, 6))
        fig.suptitle('Confidence Intervals (95%) for Key Metrics', fontsize=16, fontweight='bold')
        
        approaches = list(self.comparison_results.keys())
        metrics = ['f1_score', 'precision', 'recall']
        metric_names = ['F1 Score', 'Precision', 'Recall']
        
        for i, (metric, name) in enumerate(zip(metrics, metric_names)):
            ax = axes[i]
            
            means = []
            lower_bounds = []
            upper_bounds = []
            
            for approach in approaches:
                ci = self.comparison_results[approach]["statistical"]["confidence_intervals"][metric]
                means.append(ci['mean'])
                lower_bounds.append(ci['lower'])
                upper_bounds.append(ci['upper'])
            
            # Plot confidence intervals
            x_pos = np.arange(len(approaches))
            ax.errorbar(x_pos, means, yerr=[np.array(means) - np.array(lower_bounds), 
                                          np.array(upper_bounds) - np.array(means)], 
                       fmt='o', capsize=5, capthick=2, markersize=8)
            
            ax.set_title(name)
            ax.set_ylabel(name)
            ax.set_xticks(x_pos)
            ax.set_xticklabels(approaches)
            ax.grid(True, alpha=0.3)
            ax.set_ylim(0, 1)
        
        plt.tight_layout()
        plt.savefig('results.png/12_confidence_intervals.png', dpi=300, bbox_inches='tight')
        plt.close()
    
    # ============================================================================
    # NEW PLOTTING METHODS FOR THESIS SECTIONS
    # ============================================================================
    
    def _plot_exact_match_rates_by_approach(self):
        """Plot 1: Exact match rates by approach (bar chart with error bars)."""
        fig, ax = plt.subplots(figsize=(12, 8))
        
        approaches = list(self.comparison_results.keys())
        colors = get_colors(approaches)
        
        # Use the exact match rates from the comparison results
        exact_match_rates = []
        exact_match_stds = []
        
        for approach in approaches:
            # Get the exact match rate from the comparison results
            exact_match_rate = self.comparison_results[approach]["accuracy"]["exact_match_rate"]
            exact_match_rates.append(exact_match_rate)
            
            # Calculate standard deviation based on the rate (assuming binomial distribution)
            # For a rate p, std = sqrt(p*(1-p)/n) where n is number of queries
            n_queries = len(self.test_results)
            if n_queries > 0:
                std = np.sqrt(exact_match_rate * (1 - exact_match_rate) / n_queries)
            else:
                std = 0.0
            exact_match_stds.append(std)
        
        # Create bar chart with error bars
        bars = ax.bar(approaches, exact_match_rates, yerr=exact_match_stds, 
                     capsize=5, color=colors, alpha=0.7, edgecolor='black')
        
        # Add value labels on bars
        for bar, mean_val, std_val in zip(bars, exact_match_rates, exact_match_stds):
            ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + std_val + 0.01,
                   f'{mean_val:.3f}±{std_val:.3f}', ha='center', va='bottom', 
                   fontweight='bold', fontsize=10)
        
        ax.set_title('Exact Match Rates by Approach', fontsize=16, fontweight='bold')
        ax.set_ylabel('Exact Match Rate', fontsize=12)
        ax.set_xlabel('Search Approach', fontsize=12)
        ax.set_ylim(0, 1)
        ax.grid(True, alpha=0.3, axis='y')
        
        plt.tight_layout()
        plt.savefig('results.png/01_exact_match_rates_by_approach.png', dpi=300, bbox_inches='tight')
        plt.close()
    
    def _plot_exact_match_rates_by_query_category(self):
        """Plot 2: Exact match rates by query category (grouped bar chart)."""
        fig, ax = plt.subplots(figsize=(14, 8))
        
        approaches = list(self.comparison_results.keys())
        categories = list(self.query_categories.keys())
        colors = get_colors(approaches)
        
        # Calculate exact match rates for each approach and category
        x = np.arange(len(categories))
        width = 0.25
        
        for i, approach in enumerate(approaches):
            exact_match_rates = []
            for category in categories:
                if category in self.comparison_results[approach]["by_category"]:
                    exact_match_rates.append(self.comparison_results[approach]["by_category"][category]["exact_match_rate"])
                else:
                    exact_match_rates.append(0.0)
            
            bars = ax.bar(x + i*width, exact_match_rates, width, label=approach,
                         color=colors[i], alpha=0.7, edgecolor='black')
            
            # Add value labels on bars
            for bar, rate in zip(bars, exact_match_rates):
                ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01,
                       f'{rate:.3f}', ha='center', va='bottom', fontweight='bold', fontsize=9)
        
        ax.set_title('Exact Match Rates by Query Category', fontsize=16, fontweight='bold')
        ax.set_xlabel('Query Category', fontsize=12)
        ax.set_ylabel('Exact Match Rate', fontsize=12)
        ax.set_xticks(x + width)
        ax.set_xticklabels([cat.replace('_', ' ').title() for cat in categories], rotation=45)
        ax.legend()
        ax.set_ylim(0, 1)
        ax.grid(True, alpha=0.3, axis='y')
        
        plt.tight_layout()
        plt.savefig('results.png/02_exact_match_rates_by_query_category.png', dpi=300, bbox_inches='tight')
        plt.close()
    
    def _plot_false_positive_rates_by_approach(self):
        """Plot 3: False positive rates by approach (bar chart with error bars)."""
        fig, ax = plt.subplots(figsize=(12, 8))
        
        approaches = list(self.comparison_results.keys())
        colors = get_colors(approaches)
        
        # Calculate false positive rates from precision
        fp_means = []
        fp_stds = []
        
        for approach in approaches:
            # False positive rate = 1 - precision (since precision = TP/(TP+FP))
            precision = np.mean(self.comparison_results[approach]["accuracy"]["precision"])
            fp_rate = 1.0 - precision
            fp_means.append(fp_rate)
            
            # Calculate standard deviation
            precision_scores = self.comparison_results[approach]["accuracy"]["precision"]
            fp_scores = [1.0 - p for p in precision_scores]
            fp_stds.append(np.std(fp_scores))
        
        # Create bar chart with error bars
        bars = ax.bar(approaches, fp_means, yerr=fp_stds, 
                     capsize=5, color=colors, alpha=0.7, edgecolor='black')
        
        # Add value labels on bars
        for bar, mean_val, std_val in zip(bars, fp_means, fp_stds):
            ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + std_val + 0.01,
                   f'{mean_val:.3f}±{std_val:.3f}', ha='center', va='bottom', 
                   fontweight='bold', fontsize=10)
        
        ax.set_title('False Positive Rates by Approach', fontsize=16, fontweight='bold')
        ax.set_ylabel('False Positive Rate', fontsize=12)
        ax.set_xlabel('Search Approach', fontsize=12)
        ax.set_ylim(0, 1)
        ax.grid(True, alpha=0.3, axis='y')
        
        plt.tight_layout()
        plt.savefig('results.png/03_false_positive_rates_by_approach.png', dpi=300, bbox_inches='tight')
        plt.close()
    
    def _calculate_query_complexity_score(self, query: str) -> int:
        """Calculate complexity score for a query."""
        query_lower = query.lower()
        complexity = 0
        
        # Count filters
        if any(op in query_lower for op in ['greater than', 'less than', 'equal to', '>', '<', '=']):
            complexity += 1
        
        # Count joins/combinations
        if ' and ' in query_lower:
            complexity += 1
        
        # Count geographic constraints
        if any(loc in query_lower for loc in ['germany', 'india', 'france', 'japan', 'netherlands', 
                                              'united states', 'united kingdom', 'asia', 'europe', 
                                              'north america', 'australia']):
            complexity += 1
        
        # Count technical specifications
        if any(spec in query_lower for spec in ['consumption', 'current', 'memory', 'height', 'width', 
                                               'mass', 'diameter', 'voltage']):
            complexity += 1
        
        return complexity
    
    def _plot_false_positives_by_query_complexity(self):
        """Plot 4: False positives by query complexity (scatter plot with trend lines)."""
        fig, ax = plt.subplots(figsize=(12, 8))
        
        approaches = list(self.comparison_results.keys())
        colors = get_colors(approaches)
        
        for i, approach in enumerate(approaches):
            complexity_scores = []
            fp_rates = []
            
            # Use precision scores to calculate false positive rates
            precision_scores = self.comparison_results[approach]["accuracy"]["precision"]
            
            # Iterate through queries and calculate false positive rates
            for query_idx, query in enumerate(self.test_results.keys()):
                if query_idx < len(precision_scores):
                    complexity = self._calculate_query_complexity_score(query)
                    precision = precision_scores[query_idx]
                    
                    # False positive rate = 1 - precision
                    fp_rate = 1.0 - precision
                    
                    complexity_scores.append(complexity)
                    fp_rates.append(fp_rate)
            
            # Create scatter plot
            if complexity_scores and fp_rates:
                ax.scatter(complexity_scores, fp_rates, c=colors[i], s=60, alpha=0.6, 
                          label=approach, edgecolors='black', linewidth=0.5)
                
                # Add trend line
                if len(complexity_scores) > 1:
                    z = np.polyfit(complexity_scores, fp_rates, 1)
                    p = np.poly1d(z)
                    x_trend = np.linspace(min(complexity_scores), max(complexity_scores), 100)
                    ax.plot(x_trend, p(x_trend), color=colors[i], linestyle='--', 
                           linewidth=2, alpha=0.8)
        
        ax.set_title('False Positive Rates by Query Complexity', fontsize=16, fontweight='bold')
        ax.set_xlabel('Query Complexity Score', fontsize=12)
        ax.set_ylabel('False Positive Rate', fontsize=12)
        ax.set_ylim(0, 1)
        ax.legend()
        ax.grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.savefig('results.png/04_false_positives_by_query_complexity.png', dpi=300, bbox_inches='tight')
        plt.close()
    
    def _plot_false_negative_rates_by_approach(self):
        """Plot 5: False negative rates by approach (bar chart with error bars)."""
        fig, ax = plt.subplots(figsize=(12, 8))
        
        approaches = list(self.comparison_results.keys())
        colors = get_colors(approaches)
        
        # Calculate false negative rates from recall
        fn_means = []
        fn_stds = []
        
        for approach in approaches:
            # False negative rate = 1 - recall (since recall = TP/(TP+FN))
            recall = np.mean(self.comparison_results[approach]["accuracy"]["recall"])
            fn_rate = 1.0 - recall
            fn_means.append(fn_rate)
            
            # Calculate standard deviation
            recall_scores = self.comparison_results[approach]["accuracy"]["recall"]
            fn_scores = [1.0 - r for r in recall_scores]
            fn_stds.append(np.std(fn_scores))
        
        # Create bar chart with error bars
        bars = ax.bar(approaches, fn_means, yerr=fn_stds, 
                     capsize=5, color=colors, alpha=0.7, edgecolor='black')
        
        # Add value labels on bars
        for bar, mean_val, std_val in zip(bars, fn_means, fn_stds):
            ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + std_val + 0.01,
                   f'{mean_val:.3f}±{std_val:.3f}', ha='center', va='bottom', 
                   fontweight='bold', fontsize=10)
        
        ax.set_title('False Negative Rates by Approach', fontsize=16, fontweight='bold')
        ax.set_ylabel('False Negative Rate', fontsize=12)
        ax.set_xlabel('Search Approach', fontsize=12)
        ax.set_ylim(0, 1)
        ax.grid(True, alpha=0.3, axis='y')
        
        plt.tight_layout()
        plt.savefig('results.png/05_false_negative_rates_by_approach.png', dpi=300, bbox_inches='tight')
        plt.close()
    
    def _plot_false_negatives_by_query_category_heatmap(self):
        """Plot 6: False negatives by query category heatmap."""
        fig, ax = plt.subplots(figsize=(14, 10))
        
        approaches = list(self.comparison_results.keys())
        categories = list(self.query_categories.keys())
        
        # Create data matrix for heatmap
        data_matrix = []
        for approach in approaches:
            row = []
            for category in categories:
                if category in self.comparison_results[approach]["by_category"]:
                    # Use the recall from by_category to calculate false negative rate
                    recall = self.comparison_results[approach]["by_category"][category]["recall"]
                    fn_rate = 1.0 - recall
                    row.append(fn_rate)
                else:
                    row.append(0.0)
            data_matrix.append(row)
        
        # Create heatmap
        sns.heatmap(data_matrix, annot=True, fmt='.3f', cmap='Reds',
                   xticklabels=[cat.replace('_', ' ').title() for cat in categories],
                   yticklabels=approaches,
                   cbar_kws={'label': 'False Negative Rate'})
        
        ax.set_title('False Negative Rates by Query Category', fontsize=16, fontweight='bold')
        ax.set_xlabel('Query Category', fontsize=12)
        ax.set_ylabel('Search Approach', fontsize=12)
        
        plt.tight_layout()
        plt.savefig('results.png/06_false_negatives_by_query_category_heatmap.png', dpi=300, bbox_inches='tight')
        plt.close()
    
    def _plot_response_time_distributions(self):
        """Plot 8: Response time distributions (box plots)."""
        if not self.timing_data:
            print("Warning: No timing data available for response time distribution plot")
            return
        
        fig, ax = plt.subplots(figsize=(12, 8))
        
        approaches = list(self.comparison_results.keys())
        data = []
        labels = []
        
        for approach in approaches:
            times = list(self.timing_data.get(approach, {}).values())
            if times:
                data.append(times)
                labels.append(approach)
        
        if not data:
            print("Warning: No valid timing data found")
            return
        
        # Create box plot
        colors = get_colors(labels)
        bp = ax.boxplot(data, labels=labels, patch_artist=True, showfliers=True)
        
        # Color the boxes
        for patch, color in zip(bp['boxes'], colors):
            patch.set_facecolor(color)
            patch.set_alpha(0.7)
        
        ax.set_title('Response Time Distributions', fontsize=16, fontweight='bold')
        ax.set_ylabel('Response Time (seconds)', fontsize=12)
        ax.set_xlabel('Search Approach', fontsize=12)
        ax.grid(True, alpha=0.3, axis='y')
        
        # Use log scale if response times vary significantly
        if max([max(times) for times in data]) / min([min(times) for times in data]) > 10:
            ax.set_yscale('log')
            ax.set_ylabel('Response Time (seconds, log scale)', fontsize=12)
        
        plt.tight_layout()
        plt.savefig('results.png/08_response_time_distributions.png', dpi=300, bbox_inches='tight')
        plt.close()
    
    def _plot_response_time_vs_exact_match_rate(self):
        """Plot 8: Response time vs exact match rate (scatter plot)."""
        if not self.timing_data:
            print("Warning: No timing data available for response time vs exact match rate plot")
            return
        
        fig, ax = plt.subplots(figsize=(12, 8))
        
        approaches = list(self.comparison_results.keys())
        colors = get_colors(approaches)
        
        for i, approach in enumerate(approaches):
            if approach in self.timing_data:
                # Calculate average response time
                times = list(self.timing_data[approach].values())
                avg_time = np.mean(times)
                
                # Calculate exact match rate
                exact_match_rate = self.comparison_results[approach]["accuracy"]["exact_match_rate"]
                
                # Create scatter plot
                ax.scatter(avg_time, exact_match_rate, c=colors[i], s=200, alpha=0.7,
                          label=approach, edgecolors='black', linewidth=2)
                
                # Add approach label
                ax.annotate(approach, (avg_time, exact_match_rate), 
                           xytext=(5, 5), textcoords='offset points',
                           fontsize=12, fontweight='bold')
        
        ax.set_title('Response Time vs Exact Match Rate', fontsize=16, fontweight='bold')
        ax.set_xlabel('Average Response Time (seconds)', fontsize=12)
        ax.set_ylabel('Exact Match Rate', fontsize=12)
        ax.set_ylim(0, 1)
        ax.grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.savefig('results.png/08_response_time_vs_exact_match_rate.png', dpi=300, bbox_inches='tight')
        plt.close()
    
    def _plot_performance_summary_radar_chart(self):
        """Plot 9: Performance summary radar chart (radar/spider chart)."""
        fig, ax = plt.subplots(figsize=(12, 12), subplot_kw=dict(projection='polar'))
        
        approaches = list(self.comparison_results.keys())
        colors = get_colors(approaches)
        
        # Define metrics to include in radar chart
        metrics = ['exact_match_rate', 'precision_score', 'recall_score', 'response_time_score']
        metric_labels = ['Exact Match Rate', 'Precision Score', 'Recall Score', 'Response Time Score']
        
        # Define actual execution times (in seconds)
        execution_times = {
            "Agentic": 4.596994272832535,
            "RAG": 5.728325355969942,
            "Semantic": 1.7479787624799288
        }
        
        # Calculate normalized scores for each approach
        for i, approach in enumerate(approaches):
            scores = []
            
            # Exact match rate (already 0-1)
            exact_match_rate = self.comparison_results[approach]["accuracy"]["exact_match_rate"]
            scores.append(exact_match_rate)
            
            # Precision score (already 0-1)
            precision = np.mean(self.comparison_results[approach]["accuracy"]["precision"])
            scores.append(precision)
            
            # Recall score (already 0-1)
            recall = np.mean(self.comparison_results[approach]["accuracy"]["recall"])
            scores.append(recall)
            
            # Response time score (percentage where slowest = 100%)
            if approach in execution_times:
                # Calculate percentage: current_time / max_time * 100
                times = list(execution_times.values())
                max_time = max(times)
                
                # Convert to percentage (0-1 scale for radar chart)
                response_time_score = execution_times[approach] / max_time
            else:
                response_time_score = 0.5  # Default if no timing data
            
            scores.append(response_time_score)
            
            # Plot radar chart
            angles = np.linspace(0, 2 * np.pi, len(metrics), endpoint=False).tolist()
            scores += scores[:1]  # Close the polygon
            angles += angles[:1]
            
            ax.plot(angles, scores, 'o-', linewidth=2, label=approach, color=colors[i])
            ax.fill(angles, scores, alpha=0.25, color=colors[i])
        
        # Set up the radar chart
        ax.set_xticks(angles[:-1])
        ax.set_xticklabels(metric_labels)
        ax.set_ylim(0, 1)
        ax.set_yticks([0.2, 0.4, 0.6, 0.8, 1.0])
        ax.set_yticklabels(['0.2', '0.4', '0.6', '0.8', '1.0'])
        ax.grid(True)
        ax.legend(loc='upper right', bbox_to_anchor=(1.3, 1.0))
        
        ax.set_title('Performance Summary Radar Chart', fontsize=16, fontweight='bold', pad=20)
        
        plt.tight_layout()
        plt.savefig('results.png/09_performance_summary_radar_chart.png', dpi=300, bbox_inches='tight')
        plt.close()
    
    def _plot_error_pattern_breakdown(self):
        """Plot 10: Error pattern breakdown (stacked bar chart)."""
        fig, ax = plt.subplots(figsize=(14, 8))
        
        approaches = list(self.comparison_results.keys())
        colors = get_colors(approaches)
        
        # Define error types
        error_types = ['perfect_match', 'partial_match', 'complete_miss', 'system_error']
        error_labels = ['Perfect Match', 'Partial Match', 'Complete Miss', 'System Error']
        
        # Calculate percentages for each approach
        total_queries = len(self.test_results)
        error_data = []
        
        for approach in approaches:
            approach_errors = []
            
            # Perfect match: exact match rate
            perfect_matches = int(self.comparison_results[approach]["accuracy"]["exact_match_rate"] * total_queries)
            approach_errors.append(perfect_matches)
            
            # Partial match: partial match rate minus exact match rate
            partial_matches = int(self.comparison_results[approach]["accuracy"]["partial_match_rate"] * total_queries) - perfect_matches
            approach_errors.append(partial_matches)
            
            # Complete miss: queries with no correct results
            complete_misses = 0
            for query in self.test_results.keys():
                if query in self.comparison_results[approach].get("queries", {}):
                    predicted = set(self.comparison_results[approach]["queries"][query])
                    actual = set(self.test_results[query])
                    if not predicted.intersection(actual):
                        complete_misses += 1
                else:
                    complete_misses += 1
            approach_errors.append(complete_misses)
            
            # System error: remaining queries
            system_errors = total_queries - sum(approach_errors[:3])
            approach_errors.append(system_errors)
            
            error_data.append(approach_errors)
        
        # Create stacked bar chart
        x = np.arange(len(approaches))
        bottom = np.zeros(len(approaches))
        
        for i, (error_type, error_label) in enumerate(zip(error_types, error_labels)):
            values = [error_data[j][i] for j in range(len(approaches))]
            ax.bar(x, values, bottom=bottom, label=error_label, 
                  color=colors[i % len(colors)], alpha=0.7, edgecolor='black')
            bottom += values
        
        ax.set_title('Error Pattern Breakdown by Approach', fontsize=16, fontweight='bold')
        ax.set_xlabel('Search Approach', fontsize=12)
        ax.set_ylabel('Number of Queries', fontsize=12)
        ax.set_xticks(x)
        ax.set_xticklabels(approaches)
        ax.legend()
        ax.grid(True, alpha=0.3, axis='y')
        
        # Add total labels on bars
        for i, approach in enumerate(approaches):
            total_queries_count = sum(error_data[i])
            ax.text(i, total_queries_count + 1, f'{total_queries_count}',
                   ha='center', va='bottom', fontweight='bold', fontsize=10)
        
        plt.tight_layout()
        plt.savefig('results.png/10_error_pattern_breakdown.png', dpi=300, bbox_inches='tight')
        plt.close()
    
    def print_summary(self):
        """Print summary statistics."""
        print("\n" + "="*80)
        print("SEARCH APPROACH COMPARISON SUMMARY")
        print("="*80)
        
        approaches = list(self.comparison_results.keys())
        
        # Overall metrics
        print("\nOVERALL PERFORMANCE:")
        print("-" * 50)
        for approach in approaches:
            results = self.comparison_results[approach]
            print(f"\n{approach}:")
            print(f"  Precision: {np.mean(results['accuracy']['precision']):.3f}")
            print(f"  Recall: {np.mean(results['accuracy']['recall']):.3f}")
            print(f"  F1 Score: {np.mean(results['accuracy']['f1_score']):.3f}")
            print(f"  Exact Match Rate: {results['accuracy']['exact_match_rate']:.3f}")
            print(f"  Partial Match Rate: {results['accuracy']['partial_match_rate']:.3f}")
        
        # Robustness metrics
        print("\nROBUSTNESS METRICS:")
        print("-" * 50)
        for approach in approaches:
            results = self.comparison_results[approach]
            print(f"\n{approach}:")
            print(f"  Failure Rate: {results['robustness']['failure_rate']:.3f}")
            print(f"  Empty Query Accuracy: {results['robustness']['empty_query_accuracy']:.3f}")
            print(f"  Consistency Score: {results['robustness']['consistency_score']:.3f}")
        
        # Category performance
        print("\nCATEGORY PERFORMANCE (F1 Scores):")
        print("-" * 50)
        categories = list(self.query_categories.keys())
        for category in categories:
            print(f"\n{category.replace('_', ' ').title()}:")
            for approach in approaches:
                if category in self.comparison_results[approach]["by_category"]:
                    f1 = self.comparison_results[approach]["by_category"][category]["f1_score"]
                    print(f"  {approach}: {f1:.3f}")
                else:
                    print(f"  {approach}: N/A")

def main():
    """Main execution function."""
    print("Starting comprehensive search approach comparison...")
    
    # Initialize comparison
    comparison = SearchComparison(
        test_file="test/test_queries_with_results.json",
        agentic_file="test/test_outputs/results_agentic.json",
        rag_file="test/test_outputs/results_rag.json",
        semantic_file="test/test_outputs/results_semantic.json"
    )
    
    # Run comparison
    results = comparison.run_comparison()
    
    # Create visualizations
    comparison.create_visualizations()
    
    # Print summary
    comparison.print_summary()
    
    # Save detailed results
    with open("results.png/detailed_comparison_results.json", "w") as f:
        json.dump(results, f, indent=2)
    
    print("\nComparison completed! Check the results.png/ folder for all visualizations.")
    print("Detailed results saved in results.png/detailed_comparison_results.json")

if __name__ == "__main__":
    main()
