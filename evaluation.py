import os
import json
import pandas as pd
import numpy as np
from glob import glob
import argparse
from pathlib import Path
from collections import Counter

def calculate_metrics(errors):
    """Calculate MSE and RMSE from errors."""
    if not errors:
        return None, None
    
    mse = np.mean(np.array(errors) ** 2)
    rmse = np.sqrt(mse)
    return mse, rmse

def load_user_results(result_dir):
    """Load all user results from the result directory."""
    user_files = glob(os.path.join(result_dir, "user_*.json"))
    user_results = []
    
    print(f"Loading {len(user_files)} user result files...")
    
    for user_file in user_files:
        try:
            with open(user_file, 'r', encoding='utf-8') as f:
                user_data = json.load(f)
                user_results.append(user_data)
        except Exception as e:
            print(f"Error loading {user_file}: {e}")
            continue
    
    return user_results

def analyze_refinement_steps(user_results):
    """Analyze performance at each refinement step."""
    if not user_results:
        return {}
    
    # Get the number of refinement steps from the first user
    max_steps = len(user_results[0]['summary']['all_errors'])
    
    step_analysis = {}
    
    for step in range(max_steps):
        step_errors = []
        
        for user_result in user_results:
            if step < len(user_result['summary']['all_errors']):
                all_errors = user_result['summary']['all_errors']
                optimal_step = user_result['optimal_result']['optimal_refinement_step']
                
                # 최적 step 이후에는 최적값을 계속 사용
                if step <= optimal_step:
                    error = all_errors[step]
                else:
                    error = all_errors[optimal_step]  # 최적 step의 오차값 사용
                    
                step_errors.append(error)
        
        mse, rmse = calculate_metrics(step_errors)
        mae = np.mean(step_errors) if step_errors else None
        
        step_name = "Initial" if step == 0 else f"Refinement_{step}"
        
        step_analysis[step_name] = {
            'step': step,
            'mae': mae,
            'mse': mse,
            'rmse': rmse,
            'count': len(step_errors)
        }
    
    return step_analysis

def load_test_results(result_dir):
    """Load test results and calculate test metrics."""
    test_summary_path = os.path.join(result_dir, "test_summary.json")
    test_predictions_path = os.path.join(result_dir, "test_predictions.json")
    
    test_metrics = {}
    
    # Load test summary
    if os.path.exists(test_summary_path):
        try:
            with open(test_summary_path, 'r', encoding='utf-8') as f:
                test_summary = json.load(f)
                
            test_metrics['test_mae'] = test_summary['test_overview']['mean_absolute_error']
            test_metrics['test_rmse'] = test_summary['test_overview']['rmse']
            test_metrics['test_count'] = test_summary['test_overview']['predictions_with_ground_truth']
            
        except Exception as e:
            print(f"Error loading test summary: {e}")
    
    # Calculate test MSE from RMSE
    if 'test_rmse' in test_metrics:
        test_metrics['test_mse'] = test_metrics['test_rmse'] ** 2
    
    # Load individual test predictions for more detailed analysis
    if os.path.exists(test_predictions_path):
        try:
            with open(test_predictions_path, 'r', encoding='utf-8') as f:
                test_predictions = json.load(f)
            
            # Calculate metrics from individual predictions
            test_errors = [pred['error'] for pred in test_predictions if pred['error'] is not None]
            
            if test_errors:
                test_mse, test_rmse = calculate_metrics(test_errors)
                test_mae = np.mean(test_errors)
                
                test_metrics.update({
                    'test_mae_calculated': test_mae,
                    'test_mse_calculated': test_mse,
                    'test_rmse_calculated': test_rmse,
                    'test_count_calculated': len(test_errors)
                })
                
        except Exception as e:
            print(f"Error loading test predictions: {e}")
    
    return test_metrics

def create_analysis_dataframe(step_analysis, test_metrics):
    """Create a comprehensive analysis dataframe."""
    
    # Create refinement analysis dataframe
    refinement_data = []
    
    for step_name, metrics in step_analysis.items():
        refinement_data.append({
            'Step': step_name,
            'Step_Number': metrics['step'],
            'MAE': metrics['mae'],
            'MSE': metrics['mse'],
            'RMSE': metrics['rmse'],
            'Count': metrics['count'],
            'Type': 'Development'
        })
    
    # Add test results
    if test_metrics:
        test_row = {
            'Step': 'Test',
            'Step_Number': -1,
            'MAE': test_metrics.get('test_mae', test_metrics.get('test_mae_calculated')),
            'MSE': test_metrics.get('test_mse', test_metrics.get('test_mse_calculated')),
            'RMSE': test_metrics.get('test_rmse', test_metrics.get('test_rmse_calculated')),
            'Count': test_metrics.get('test_count', test_metrics.get('test_count_calculated')),
            'Type': 'Test'
        }
        refinement_data.append(test_row)
    
    df = pd.DataFrame(refinement_data)
    return df

def create_detailed_analysis(user_results):
    """Create detailed per-user analysis."""
    detailed_data = []
    
    for user_result in user_results:
        user_id = user_result['user_info']['user_idx']
        ground_truth = user_result['user_info']['ground_truth']
        all_errors = user_result['summary']['all_errors']
        optimal_step = user_result['optimal_result']['optimal_refinement_step']
        
        optimal_error = all_errors[optimal_step]  # 최적 step의 오차값
        for step, error in enumerate(all_errors):
            # 최적 step 이후에는 최적값을 계속 사용
            effective_error = error if step <= optimal_step else optimal_error
            step_name = "Initial" if step == 0 else f"Refinement_{step}"
            
            detailed_data.append({
                'User_ID': user_id,
                'Step': step_name,
                'Step_Number': step,
                'Ground_Truth': ground_truth,
                'Absolute_Error': effective_error,
                'Squared_Error': effective_error ** 2,
                'Is_Optimal': (step == optimal_step),
                'Optimal_Step': optimal_step
            })
    
    return pd.DataFrame(detailed_data)

def analyze_optimal_step_distribution(user_results):
    """Analyze distribution of optimal refinement steps across users."""
    if not user_results:
        return {}
    
    optimal_steps = []
    for user_result in user_results:
        optimal_step = user_result['optimal_result']['optimal_refinement_step']
        optimal_steps.append(optimal_step)
    
    # Count occurrences of each optimal step
    step_counts = Counter(optimal_steps)
    
    # Get max step to ensure we show all steps
    max_step = max(optimal_steps) if optimal_steps else 0
    
    # Create comprehensive distribution
    step_distribution = {}
    total_users = len(optimal_steps)
    
    for step in range(max_step + 1):
        count = step_counts.get(step, 0)
        percentage = (count / total_users) * 100 if total_users > 0 else 0
        
        step_name = "Initial" if step == 0 else f"Refinement_{step}"
        step_distribution[step_name] = {
            'step': step,
            'user_count': count,
            'percentage': percentage
        }
    
    return step_distribution, total_users

def analyze_experiment(result_dir, output_dir=None):
    """Analyze a single experiment result."""
    if output_dir is None:
        output_dir = result_dir
    
    print(f"Analyzing experiment results in: {result_dir}")
    
    # Load user results
    user_results = load_user_results(result_dir)
    
    if not user_results:
        print("No user results found!")
        return
    
    # Analyze optimal step distribution
    step_distribution, total_users = analyze_optimal_step_distribution(user_results)
    
    # Analyze refinement steps
    step_analysis = analyze_refinement_steps(user_results)
    
    # Load test results
    test_metrics = load_test_results(result_dir)
    
    # Create analysis dataframes
    summary_df = create_analysis_dataframe(step_analysis, test_metrics)
    detailed_df = create_detailed_analysis(user_results)
    
    # Print optimal step distribution
    print("\n" + "="*60)
    print("OPTIMAL REFINEMENT STEP DISTRIBUTION")
    print("="*60)
    print(f"Total Users: {total_users}")
    print("-" * 40)
    
    for step_name, dist_info in step_distribution.items():
        print(f"{step_name:<15}: {dist_info['user_count']:>3}명 ({dist_info['percentage']:>5.1f}%)")
    
    # Print summary
    print("\n" + "="*60)
    print("REFINEMENT ANALYSIS SUMMARY")
    print("="*60)
    print(summary_df.to_string(index=False, float_format='%.4f'))
    
    # Save results
    experiment_name = os.path.basename(result_dir)
    summary_path = os.path.join(output_dir, f"{experiment_name}_analysis_summary.csv")
    detailed_path = os.path.join(output_dir, f"{experiment_name}_analysis_detailed.csv")
    
    # Save optimal step distribution
    distribution_data = []
    for step_name, dist_info in step_distribution.items():
        distribution_data.append({
            'Step': step_name,
            'Step_Number': dist_info['step'],
            'User_Count': dist_info['user_count'],
            'Percentage': dist_info['percentage']
        })
    
    distribution_df = pd.DataFrame(distribution_data)
    distribution_path = os.path.join(output_dir, f"{experiment_name}_optimal_step_distribution.csv")
    
    summary_df.to_csv(summary_path, index=False, float_format='%.6f')
    detailed_df.to_csv(detailed_path, index=False, float_format='%.6f')
    distribution_df.to_csv(distribution_path, index=False, float_format='%.2f')
    
    print(f"\nResults saved:")
    print(f"Summary: {summary_path}")
    print(f"Detailed: {detailed_path}")
    print(f"Optimal Step Distribution: {distribution_path}")
    
    return summary_df, detailed_df, distribution_df

def main():
    parser = argparse.ArgumentParser(description="Analyze refinement experiment results")
    
    parser.add_argument(
        "--result_dir", 
        type=str, 
        required=True,
        help="Path to experiment result directory"
    )
    
    parser.add_argument(
        "--output_dir", 
        type=str, 
        default=".", 
        help="Output directory for analysis results (default: current directory)"
    )
    
    args = parser.parse_args()
    
    # Create output directory
    os.makedirs(args.output_dir, exist_ok=True)
    
    # Analyze single experiment
    analyze_experiment(args.result_dir, args.output_dir)

if __name__ == "__main__":
    main() 