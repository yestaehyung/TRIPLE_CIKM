import os
from vllm import LLM, SamplingParams
from vllm.sampling_params import GuidedDecodingParams
from pydantic import BaseModel
import ast
import json
import pandas as pd
from tqdm import tqdm
import random
from sklearn.metrics import mean_squared_error, mean_absolute_error
import numpy as np
import argparse

os.environ["HF_HOME"] = "/data/hf_cache"  
os.environ["HF_TOKEN"] = "YOUR_HF_TOKEN_HERE"

# Pydantic Models
class Profile(BaseModel):
    attitude: str
    subjective_norm: str
    perceived_behavioral_control: str

class Rating(BaseModel):
    explanation: str
    rating: float

def load_prompt(prompt_name):
    """Load prompt from text file.
    
    Args:
        prompt_name (str): Name of the prompt file without extension
        
    Returns:
        str: Prompt content
    """
    prompt_path = f"prompts/{prompt_name}.txt"
    try:
        with open(prompt_path, 'r', encoding='utf-8') as f:
            return f.read().strip()
    except FileNotFoundError:
        raise FileNotFoundError(f"Prompt file not found: {prompt_path}")

class SequentialTPBProfileSystem:    
    def __init__(self, model_name="meta-llama/Llama-3.2-3B-Instruct", tensor_parallel_size=2, 
                 max_refinements=5, error_threshold=0.5, batch_size=32, max_retries=3, max_reviews_to_use=None,
                 evaluate_review0_to_review1=False):
        self.model_name = model_name
        self.model_filename = model_name.replace("/", "_").replace("-", "_").replace(":", "_")
        self.max_refinements = max_refinements
        self.error_threshold = error_threshold
        self.batch_size = batch_size
        self.max_retries = max_retries
        self.max_reviews_to_use = max_reviews_to_use
        self.evaluate_review0_to_review1 = evaluate_review0_to_review1
        
        self.llm = LLM(
            model=model_name, 
            tensor_parallel_size=tensor_parallel_size, 
            task="generate", 
             dtype='bfloat16',
            disable_log_stats=True
        )
        
        self.profile_schema = Profile.model_json_schema()
        self.rating_schema = Rating.model_json_schema()
        
        self.profile_guided_decoding_params = GuidedDecodingParams(json=self.profile_schema)
        self.rating_guided_decoding_params = GuidedDecodingParams(json=self.rating_schema)
    
    def create_output_directory(self):
        folder_name = f"{self.model_filename}_sequential_ref{self.max_refinements}"
        if self.max_reviews_to_use is not None:
            folder_name += f"_reviews{self.max_reviews_to_use}"
        output_dir = f"./sequential_refinement/{folder_name}"
        os.makedirs(output_dir, exist_ok=True)
        return output_dir
    
    def load_data(self, questions_path='./datasets/time_based_dev_questions.json',
                  outputs_path='./datasets/time_based_dev_outputs.json',
                  testset_path='./datasets/testset.csv'):
        with open(questions_path, 'r') as f:
            data = json.load(f)
        with open(outputs_path, 'r') as f:
            answer = json.load(f)
        test_df = pd.read_csv(testset_path)
        
        return data, answer, test_df
    
    def generate_profiles_batch(self, histories):
        batch_prompts = []
        for history in histories:
            prompt = load_prompt("profile_generate").format(history=history)
            batch_prompts.append([{"role": "user", "content": prompt}])
        
        sampling_params = SamplingParams(
            guided_decoding=self.profile_guided_decoding_params, 
            temperature=0, 
            top_p=0.95, 
            max_tokens=1000
        )
        
        # Try batch processing
        try:
            outputs = self.llm.chat(batch_prompts, sampling_params, use_tqdm=False)
            
            # Parse outputs and retry only on JSON parsing errors
            results = []
            failed_indices = []
            
            for i, output in enumerate(outputs):
                try:
                    profile_text = output.outputs[0].text
                    # Try to parse as JSON to validate format
                    ast.literal_eval(profile_text)
                    results.append(profile_text)
                except (SyntaxError, ValueError) as e:
                    print(f"JSON parsing error for profile {i}: {e}")
                    failed_indices.append(i)
                    results.append(None)
                except Exception as e:
                    print(f"Other error for profile {i}: {e}")
                    results.append('{"attitude": "neutral attitude towards the product", "subjective_norm": "no clear social influence", "perceived_behavioral_control": "moderate control over usage"}')
            
            # Retry only failed JSON parsing cases
            if failed_indices:
                print(f"Retrying {len(failed_indices)} profiles with JSON parsing errors")
                for attempt in range(self.max_retries - 1):  # -1 because we already tried once
                    if not failed_indices:
                        break
                    
                    retry_prompts = [batch_prompts[i] for i in failed_indices]
                    try:
                        retry_outputs = self.llm.chat(retry_prompts, sampling_params, use_tqdm=False)
                        
                        new_failed_indices = []
                        for j, idx in enumerate(failed_indices):
                            try:
                                profile_text = retry_outputs[j].outputs[0].text
                                ast.literal_eval(profile_text)
                                results[idx] = profile_text
                            except (SyntaxError, ValueError):
                                new_failed_indices.append(idx)
                        
                        failed_indices = new_failed_indices
                        
                    except Exception as e:
                        print(f"Non-parsing error in retry attempt {attempt + 1}: {e}")
                        break
                
                # Fill remaining failed cases with default
                for idx in failed_indices:
                    results[idx] = '{"attitude": "neutral attitude towards the product", "subjective_norm": "no clear social influence", "perceived_behavioral_control": "moderate control over usage"}'
            
            return results
            
        except Exception as e:
            print(f"Batch processing failed: {e}. Using default profiles.")
            # Return default profiles for all
            return ['{"attitude": "neutral attitude towards the product", "subjective_norm": "no clear social influence", "perceived_behavioral_control": "moderate control over usage"}'] * len(histories)
    
    def predict_ratings_batch(self, profiles, reviews):
        batch_prompts = []
        for profile, review in zip(profiles, reviews):
            prompt = load_prompt("rating_predict").format(profile=profile, review=review)
            batch_prompts.append([{"role": "user", "content": prompt}])
        
        sampling_params = SamplingParams(
            guided_decoding=self.rating_guided_decoding_params, 
            temperature=0, 
            top_p=0.95, 
            max_tokens=1000
        )
        
        # Try batch processing
        try:
            outputs = self.llm.chat(batch_prompts, sampling_params, use_tqdm=False)
            
            # Parse outputs and retry only on JSON parsing errors
            results = []
            failed_indices = []
            
            for i, output in enumerate(outputs):
                try:
                    rating_result = ast.literal_eval(output.outputs[0].text)
                    results.append(rating_result)
                except (SyntaxError, ValueError) as e:
                    print(f"JSON parsing error for rating {i}: {e}")
                    failed_indices.append(i)
                    results.append(None)
                except Exception as e:
                    print(f"Other error for rating {i}: {e}")
                    results.append({"explanation": "Error in processing", "rating": 3.0})
            
            # Retry only failed JSON parsing cases
            if failed_indices:
                print(f"Retrying {len(failed_indices)} ratings with JSON parsing errors")
                for attempt in range(self.max_retries - 1):
                    if not failed_indices:
                        break
                    
                    retry_prompts = [batch_prompts[i] for i in failed_indices]
                    try:
                        retry_outputs = self.llm.chat(retry_prompts, sampling_params, use_tqdm=False)
                        
                        new_failed_indices = []
                        for j, idx in enumerate(failed_indices):
                            try:
                                rating_result = ast.literal_eval(retry_outputs[j].outputs[0].text)
                                results[idx] = rating_result
                            except (SyntaxError, ValueError):
                                new_failed_indices.append(idx)
                        
                        failed_indices = new_failed_indices
                        
                    except Exception as e:
                        print(f"Non-parsing error in rating retry attempt {attempt + 1}: {e}")
                        break
                
                # Fill remaining failed cases with default
                for idx in failed_indices:
                    results[idx] = {"explanation": "Failed to parse JSON", "rating": 3.0}
            
            return results
            
        except Exception as e:
            print(f"Batch rating prediction failed: {e}. Using default ratings.")
            # Return default ratings for all
            return [{"explanation": "Batch processing failed", "rating": 3.0}] * len(profiles)
    
    def refine_profiles_batch(self, histories, ground_truths, profiles, predictions, explanations):
        batch_prompts = []
        for history, gt, profile, pred, explanation in zip(histories, ground_truths, profiles, predictions, explanations):
            prompt = load_prompt("profile_refine").format(
                history=history,
                gt=gt,
                profile=profile,
                pred=pred,
                explanation=explanation
            )
            batch_prompts.append([{"role": "user", "content": prompt}])
        
        sampling_params = SamplingParams(
            guided_decoding=self.profile_guided_decoding_params, 
            temperature=0, 
            top_p=0.95, 
            max_tokens=1000
        )
        
        # Try batch processing
        try:
            outputs = self.llm.chat(batch_prompts, sampling_params, use_tqdm=False)
            
            # Parse outputs and retry only on JSON parsing errors
            results = []
            failed_indices = []
            
            for i, output in enumerate(outputs):
                try:
                    refined_profile = output.outputs[0].text
                    # Validate JSON format
                    ast.literal_eval(refined_profile)
                    results.append(refined_profile)
                except (SyntaxError, ValueError) as e:
                    print(f"JSON parsing error for refinement {i}: {e}")
                    failed_indices.append(i)
                    results.append(None)
                except Exception as e:
                    print(f"Other error for refinement {i}: {e}")
                    results.append(profiles[i])  # Keep original profile
            
            # Retry only failed JSON parsing cases
            if failed_indices:
                print(f"Retrying {len(failed_indices)} refinements with JSON parsing errors")
                for attempt in range(self.max_retries - 1):
                    if not failed_indices:
                        break
                    
                    retry_prompts = [batch_prompts[i] for i in failed_indices]
                    try:
                        retry_outputs = self.llm.chat(retry_prompts, sampling_params, use_tqdm=False)
                        
                        new_failed_indices = []
                        for j, idx in enumerate(failed_indices):
                            try:
                                refined_profile = retry_outputs[j].outputs[0].text
                                ast.literal_eval(refined_profile)
                                results[idx] = refined_profile
                            except (SyntaxError, ValueError):
                                new_failed_indices.append(idx)
                        
                        failed_indices = new_failed_indices
                        
                    except Exception as e:
                        print(f"Non-parsing error in refinement retry attempt {attempt + 1}: {e}")
                        break
                
                # Fill remaining failed cases with original profiles
                for idx in failed_indices:
                    results[idx] = profiles[idx]
            
            return results
            
        except Exception as e:
            print(f"Batch profile refinement failed: {e}. Keeping original profiles.")
            # Return original profiles for all
            return profiles
    
    def process_all_users_sequential(self, data, test_df, save_results=True):
        # Create output directory if saving results
        output_dir = None
        if save_results:
            output_dir = self.create_output_directory()
            print(f"Results will be saved to: {output_dir}")
        
        # Filter users and prepare data
        valid_users = []
        for user_data in data:
            user_id = user_data['id']
            profile_list = user_data['profile']
            
            # Limit the number of reviews to use if specified
            if self.max_reviews_to_use is not None:
                profile_list = profile_list[-self.max_reviews_to_use:]
            
            # Check if user has enough reviews (at least 1)
            if len(profile_list) < 1:
                continue
                
            valid_users.append({
                'user_id': user_id,
                'profile_list': profile_list,
                'original_total_reviews': len(user_data['profile']),
                'total_reviews': len(profile_list)
            })
        
        print(f"Processing {len(valid_users)} valid users (out of {len(data)} total users)")
        
        # Initialize user results
        user_results = []
        for user in valid_users:
            user_result = {
                'user_id': user['user_id'],
                'total_reviews': user['total_reviews'],
                'original_total_reviews': user['original_total_reviews'],
                'max_reviews_to_use': self.max_reviews_to_use,
                'review_steps': [],
                'final_optimal_profile': None,
                'sequential_errors': [],
                'step_wise_predictions': [],  # Store prediction performance at each step
                'overall_summary': {}
            }
            user_results.append(user_result)
        
        # Initialize current profiles for all users
        current_profiles = [None] * len(valid_users)
        
        # Find maximum number of reviews across all users for total progress calculation
        max_reviews = max(user['total_reviews'] for user in valid_users)
        total_processing_tasks = len(valid_users) * max_reviews
        
        # Single progress bar for entire processing
        main_pbar = tqdm(total=total_processing_tasks, 
                        desc="Processing Sequential Steps", 
                        unit="user-step")
        
        completed_tasks = 0
        
        # Process each step (from oldest to newest) in batch
        for step in range(max_reviews):
            # Prepare data for this step
            step_users = []
            step_reviews = []
            step_ground_truths = []
            step_user_indices = []
            
            for user_idx, user in enumerate(valid_users):
                # Calculate which review index this step corresponds to (chronological order)
                review_idx = step
                
                # Skip if this user doesn't have this many reviews
                if review_idx >= user['total_reviews']:
                    completed_tasks += 1
                    main_pbar.update(1)
                    continue
                
                current_review = user['profile_list'][review_idx]
                review_text = current_review['text']
                ground_truth = float(current_review['score'])
                
                step_users.append(user)
                step_reviews.append(review_text)
                step_ground_truths.append(ground_truth)
                step_user_indices.append(user_idx)
            
            if not step_users:
                continue
            
            # NEW LOGIC: First predict with current profiles (if not first step) - MOVED OUTSIDE BATCH LOOP
            if step > 0:
                # Use profiles from previous step to predict current reviews
                step_current_profiles = [current_profiles[idx] for idx in step_user_indices]
                
                # Predict current reviews with previous step's optimal profiles
                print(f"\n--- Predicting step {step+1} reviews with step {step} profiles ---")
                step_predictions = self.predict_ratings_batch(step_current_profiles, step_reviews)
                step_errors = [abs(pred['rating'] - gt) for pred, gt in zip(step_predictions, step_ground_truths)]
                
                # Store step-wise prediction results
                for i, user_idx in enumerate(step_user_indices):
                    step_prediction = {
                        'step': step + 1,
                        'review_index': step,
                        'predicted_with_profile_from_step': step,
                        'review_text': step_reviews[i],
                        'ground_truth': step_ground_truths[i],
                        'predicted_rating': step_predictions[i]['rating'],
                        'explanation': step_predictions[i]['explanation'],
                        'error': step_errors[i],
                        'profile_used': step_current_profiles[i]
                    }
                    user_results[user_idx]['step_wise_predictions'].append(step_prediction)
                
                print(f"Step {step+1} prediction performance: {np.mean(step_errors):.4f} mean error")
            
            # Process users in batches of batch_size
            num_batches = (len(step_users) + self.batch_size - 1) // self.batch_size
            
            for batch_idx in range(num_batches):
                start_idx = batch_idx * self.batch_size
                end_idx = min(start_idx + self.batch_size, len(step_users))
                
                batch_users = step_users[start_idx:end_idx]
                batch_reviews = step_reviews[start_idx:end_idx]
                batch_ground_truths = step_ground_truths[start_idx:end_idx]
                batch_user_indices = step_user_indices[start_idx:end_idx]
                
                main_pbar.set_description(f"Step {step+1}/{max_reviews}, Batch {batch_idx+1}/{num_batches}")
                
                # Step 1: Generate or use profiles for this batch
                if step == 0:
                    # First step: generate initial profiles from reviews (batch)
                    batch_current_profiles = self.generate_profiles_batch(batch_reviews)
                else:
                    # Use optimal profiles from previous step
                    batch_current_profiles = [current_profiles[idx] for idx in batch_user_indices]
                
                # Step 2: Initial predictions for profile updating (batch)
                batch_initial_predictions = self.predict_ratings_batch(batch_current_profiles, batch_reviews)
                batch_initial_errors = [abs(pred['rating'] - gt) for pred, gt in zip(batch_initial_predictions, batch_ground_truths)]
                
                # Initialize tracking for this batch
                batch_step_results = []
                for i, user_idx in enumerate(batch_user_indices):
                    review_idx = step  # Now using chronological order
                    step_result = {
                        'step': step,
                        'review_index': review_idx,
                        'review_text': batch_reviews[i],
                        'ground_truth': batch_ground_truths[i],
                        'is_initial_step': step == 0,
                        'profiles_history': [batch_current_profiles[i]],
                        'predictions_history': [batch_initial_predictions[i]],
                        'errors_history': [batch_initial_errors[i]],
                        'refinement_history': [],
                        'optimal_profile': batch_current_profiles[i],
                        'optimal_prediction': batch_initial_predictions[i],
                        'optimal_error': batch_initial_errors[i],
                        'optimal_refinement_step': 0
                    }
                    batch_step_results.append(step_result)
                
                # For first step, also store prediction performance (self-prediction)
                if step == 0:
                    for i, user_idx in enumerate(batch_user_indices):
                        step_prediction = {
                            'step': step + 1,
                            'review_index': step,
                            'predicted_with_profile_from_step': step + 1,  # Same step (self-prediction)
                            'review_text': batch_reviews[i],
                            'ground_truth': batch_ground_truths[i],
                            'predicted_rating': batch_initial_predictions[i]['rating'],
                            'explanation': batch_initial_predictions[i]['explanation'],
                            'error': batch_initial_errors[i],
                            'profile_used': batch_current_profiles[i]
                        }
                        user_results[user_idx]['step_wise_predictions'].append(step_prediction)
                
                # Step 3: Refinement iterations for this batch
                current_working_profiles = batch_current_profiles.copy()
                current_working_predictions = batch_initial_predictions.copy()
                
                for refinement_iter in range(self.max_refinements):
                    # Batch refine profiles
                    batch_refined_profiles = self.refine_profiles_batch(
                        batch_reviews, 
                        batch_ground_truths, 
                        current_working_profiles,
                        [pred['rating'] for pred in current_working_predictions],
                        [pred['explanation'] for pred in current_working_predictions]
                    )
                    
                    # Batch predict with refined profiles
                    batch_refined_predictions = self.predict_ratings_batch(batch_refined_profiles, batch_reviews)
                    batch_refined_errors = [abs(pred['rating'] - gt) for pred, gt in zip(batch_refined_predictions, batch_ground_truths)]
                    
                    # Update step results for this batch
                    for i, step_result in enumerate(batch_step_results):
                        step_result['profiles_history'].append(batch_refined_profiles[i])
                        step_result['predictions_history'].append(batch_refined_predictions[i])
                        step_result['errors_history'].append(batch_refined_errors[i])
                        
                        # Update optimal if this is better
                        if batch_refined_errors[i] < step_result['optimal_error']:
                            step_result['optimal_profile'] = batch_refined_profiles[i]
                            step_result['optimal_prediction'] = batch_refined_predictions[i]
                            step_result['optimal_error'] = batch_refined_errors[i]
                            step_result['optimal_refinement_step'] = refinement_iter + 1
                        
                        # Record refinement history
                        refinement_record = {
                            'iteration': refinement_iter + 1,
                            'previous_error': current_working_predictions[i] and abs(current_working_predictions[i]['rating'] - batch_ground_truths[i]),
                            'new_error': batch_refined_errors[i],
                            'error_improvement': (abs(current_working_predictions[i]['rating'] - batch_ground_truths[i]) - batch_refined_errors[i]) if current_working_predictions[i] else 0,
                            'refined_profile': batch_refined_profiles[i],
                            'refined_prediction': batch_refined_predictions[i]
                        }
                        step_result['refinement_history'].append(refinement_record)
                    
                    # Update working profiles/predictions for next iteration
                    current_working_profiles = batch_refined_profiles
                    current_working_predictions = batch_refined_predictions
                
                # Store optimal profiles for next step and update user results
                for i, user_idx in enumerate(batch_user_indices):
                    current_profiles[user_idx] = batch_step_results[i]['optimal_profile']
                    user_results[user_idx]['review_steps'].append(batch_step_results[i])
                    user_results[user_idx]['sequential_errors'].append(batch_step_results[i]['optimal_error'])
                
                # Update progress
                completed_tasks += len(batch_users)
                main_pbar.update(len(batch_users))
                
                # Update postfix with current batch performance
                batch_errors = [result['optimal_error'] for result in batch_step_results]
                main_pbar.set_postfix({
                    'users_in_batch': len(batch_users),
                    'total_completed': completed_tasks,
                    'batch_size': self.batch_size,
                    'batch_error': f'{np.mean(batch_errors):.4f}'
                })
        
        main_pbar.close()
        
        # Finalize user results
        print("\nFinalizing user results...")
        for user_idx, user_result in enumerate(user_results):
            user_result['final_optimal_profile'] = current_profiles[user_idx]
            
            # Calculate overall summary
            if user_result['sequential_errors']:
                # Calculate step-wise prediction summary
                step_prediction_errors = [pred['error'] for pred in user_result['step_wise_predictions']]
                
                user_result['overall_summary'] = {
                    'total_steps': len(user_result['review_steps']),
                    'mean_error': float(np.mean(user_result['sequential_errors'])),
                    'median_error': float(np.median(user_result['sequential_errors'])),
                    'min_error': float(np.min(user_result['sequential_errors'])),
                    'max_error': float(np.max(user_result['sequential_errors'])),
                    'total_refinements_performed': sum(len(step['refinement_history']) for step in user_result['review_steps']),
                    'steps_improved_by_refinement': len([step for step in user_result['review_steps'] if step['optimal_refinement_step'] > 0]),
                    # NEW: Add step-wise prediction performance summary
                    'step_wise_prediction_performance': {
                        'mean_error': float(np.mean(step_prediction_errors)) if step_prediction_errors else 0,
                        'median_error': float(np.median(step_prediction_errors)) if step_prediction_errors else 0,
                        'total_predictions': len(step_prediction_errors)
                    }
                }
            
            # Save individual user results
            if save_results:
                self.save_user_results(user_result, output_dir)
        
        # Save batch summary
        if save_results and user_results:
            self.save_batch_summary_with_step_predictions(user_results, output_dir)
        
        print(f"✅ Processing complete: {len(user_results)} users processed")
        if user_results:
            all_errors = []
            for result in user_results:
                all_errors.extend(result['sequential_errors'])
            print(f"📊 Overall mean error: {np.mean(all_errors):.4f}")
            
            # Print step-wise prediction performance summary
            all_step_prediction_errors = []
            for result in user_results:
                all_step_prediction_errors.extend([pred['error'] for pred in result['step_wise_predictions']])
            if all_step_prediction_errors:
                print(f"📊 Step-wise prediction mean error: {np.mean(all_step_prediction_errors):.4f}")
        
        return user_results, final_test_predictions

    def predict_test_reviews_for_step(self, user_results, test_df, current_profiles, step_num):
        """Predict test reviews using profiles at a specific step.
        
        Args:
            user_results (list): Current user results
            test_df (DataFrame): Test dataset
            current_profiles (list): Current profiles for each user
            step_num (int): Current step number
            
        Returns:
            list: Test predictions for this step
        """
        # Create mapping from user_id to current profile
        user_profiles = {}
        
        for i, result in enumerate(user_results):
            if result is not None and current_profiles[i] is not None:
                user_profiles[result['user_id']] = current_profiles[i]
        
        if not user_profiles:
            print(f"No valid profiles found for step {step_num}")
            return []
        
        print(f"Making test predictions for step {step_num} with {len(user_profiles)} users...")
        
        # Prepare batch data for test predictions
        batch_profiles = []
        batch_reviews = []
        batch_metadata = []
        
        for idx, test_row in test_df.iterrows():
            user_id = str(test_row['id'])
            review_text = test_row['review']
            ground_truth = test_row['ground_truth']
            
            if user_id in user_profiles:
                profile = user_profiles[user_id]
                
                batch_profiles.append(profile)
                batch_reviews.append(review_text)
                batch_metadata.append({
                    'test_idx': idx,
                    'user_id': user_id,
                    'review': review_text,
                    'ground_truth': ground_truth,
                    'profile_used': profile,
                    'step': step_num,
                    'approach': f'sequential_step_{step_num}'
                })
        
        if not batch_profiles:
            print(f"No valid test data found for step {step_num}.")
            return []
        
        print(f"Step {step_num}: Found {len(batch_profiles)} valid test cases")
        
        # Batch processing for test predictions
        try:
            batch_prediction_results = self.predict_ratings_batch(batch_profiles, batch_reviews)
        except Exception as e:
            print(f"Error in batch test prediction for step {step_num}: {e}")
            # Fallback to individual processing
            batch_prediction_results = []
            for profile, review in zip(batch_profiles, batch_reviews):
                try:
                    pred = self.predict_ratings_batch([profile], [review])[0]
                    batch_prediction_results.append(pred)
                except Exception:
                    batch_prediction_results.append({"explanation": "Failed to generate test prediction", "rating": 3.0})
        
        # Combine predictions with metadata
        test_predictions = []
        for i, (metadata, prediction) in enumerate(zip(batch_metadata, batch_prediction_results)):
            try:
                test_prediction = {
                    'test_idx': metadata['test_idx'],
                    'user_id': metadata['user_id'],
                    'review': metadata['review'],
                    'ground_truth': metadata['ground_truth'],
                    'predicted_rating': prediction['rating'],
                    'explanation': prediction['explanation'],
                    'profile_used': metadata['profile_used'],
                    'step': metadata['step'],
                    'approach': metadata['approach'],
                    'error': abs(prediction['rating'] - metadata['ground_truth']) if metadata['ground_truth'] is not None else None
                }
                test_predictions.append(test_prediction)
            except Exception as e:
                print(f"Error processing test prediction {i} for step {step_num}: {e}")
                continue
        
        # Print step summary
        if test_predictions:
            step_errors = [p['error'] for p in test_predictions if p['error'] is not None]
            if step_errors:
                print(f"Step {step_num} test performance: {np.mean(step_errors):.4f} mean error ({len(step_errors)} predictions)")
        
        return test_predictions

    def predict_final_test_reviews(self, user_results, test_df, current_profiles):
        """Predict test reviews using final optimal profiles.
        
        Args:
            user_results (list): User results with final profiles
            test_df (DataFrame): Test dataset
            current_profiles (list): Final profiles for each user
            
        Returns:
            list: Final test predictions
        """
        # Create mapping from user_id to final profile
        user_profiles = {}
        
        for i, result in enumerate(user_results):
            if result is not None and current_profiles[i] is not None:
                user_profiles[result['user_id']] = current_profiles[i]
        
        if not user_profiles:
            print("No valid final profiles found for testing")
            return []
        
        print(f"Making final test predictions with {len(user_profiles)} users...")
        
        # Prepare batch data for test predictions
        batch_profiles = []
        batch_reviews = []
        batch_metadata = []
        
        for idx, test_row in test_df.iterrows():
            user_id = str(test_row['id'])
            review_text = test_row['review']
            ground_truth = test_row['ground_truth']
            
            if user_id in user_profiles:
                profile = user_profiles[user_id]
                
                batch_profiles.append(profile)
                batch_reviews.append(review_text)
                batch_metadata.append({
                    'test_idx': idx,
                    'user_id': user_id,
                    'review': review_text,
                    'ground_truth': ground_truth,
                    'profile_used': profile,
                    'approach': 'final_sequential_profile'
                })
        
        if not batch_profiles:
            print("No valid test data found for final evaluation.")
            return []
        
        print(f"Found {len(batch_profiles)} valid test cases for final evaluation")
        
        # Batch processing for test predictions
        try:
            batch_prediction_results = self.predict_ratings_batch(batch_profiles, batch_reviews)
        except Exception as e:
            print(f"Error in final test prediction: {e}")
            # Fallback to individual processing
            batch_prediction_results = []
            for profile, review in zip(batch_profiles, batch_reviews):
                try:
                    pred = self.predict_ratings_batch([profile], [review])[0]
                    batch_prediction_results.append(pred)
                except Exception:
                    batch_prediction_results.append({"explanation": "Failed to generate test prediction", "rating": 3.0})
        
        # Combine predictions with metadata
        test_predictions = []
        for i, (metadata, prediction) in enumerate(zip(batch_metadata, batch_prediction_results)):
            try:
                test_prediction = {
                    'test_idx': metadata['test_idx'],
                    'user_id': metadata['user_id'],
                    'review': metadata['review'],
                    'ground_truth': metadata['ground_truth'],
                    'predicted_rating': prediction['rating'],
                    'explanation': prediction['explanation'],
                    'profile_used': metadata['profile_used'],
                    'approach': metadata['approach'],
                    'error': abs(prediction['rating'] - metadata['ground_truth']) if metadata['ground_truth'] is not None else None
                }
                test_predictions.append(test_prediction)
            except Exception as e:
                print(f"Error processing final test prediction {i}: {e}")
                continue
        
        # Print final test summary
        if test_predictions:
            test_errors = [p['error'] for p in test_predictions if p['error'] is not None]
            if test_errors:
                print(f"Final test performance: {np.mean(test_errors):.4f} mean error ({len(test_errors)} predictions)")
        
        return test_predictions

    def save_final_test_results(self, test_predictions, output_dir):
        """Save final test results.
        
        Args:
            test_predictions (list): Final test predictions
            output_dir (str): Output directory
        """
        if not test_predictions:
            print("No final test predictions to save.")
            return
        
        # Save detailed predictions
        predictions_path = os.path.join(output_dir, "final_test_predictions.json")
        with open(predictions_path, 'w', encoding='utf-8') as f:
            json.dump(test_predictions, f, indent=2, ensure_ascii=False)
        
        print(f"Final test predictions saved to: {predictions_path}")
        
        # Create and save test summary
        predictions_with_gt = [p for p in test_predictions if p['ground_truth'] is not None]
        if predictions_with_gt:
            test_errors = [p['error'] for p in predictions_with_gt]
            
            test_summary = {
                "test_overview": {
                    "approach": "final_sequential_profile",
                    "total_predictions": len(test_predictions),
                    "predictions_with_ground_truth": len(predictions_with_gt),
                    "mean_absolute_error": float(np.mean(test_errors)),
                    "median_absolute_error": float(np.median(test_errors)),
                    "rmse": float(np.sqrt(np.mean(np.array(test_errors)**2))),
                    "min_error": float(np.min(test_errors)),
                    "max_error": float(np.max(test_errors)),
                    "std_error": float(np.std(test_errors))
                },
                "detailed_results": [
                    {
                        "user_id": p['user_id'],
                        "predicted_rating": p['predicted_rating'],
                        "ground_truth": p['ground_truth'],
                        "error": p['error']
                    }
                    for p in predictions_with_gt
                ]
            }
            
            # Save test summary
            summary_path = os.path.join(output_dir, "final_test_summary.json")
            with open(summary_path, 'w', encoding='utf-8') as f:
                json.dump(test_summary, f, indent=2, ensure_ascii=False)
            
            print(f"Final test summary saved to: {summary_path}")
            print(f"Final test predictions: {len(test_predictions)} total, {len(predictions_with_gt)} with ground truth")
            print(f"Mean Absolute Error: {np.mean(test_errors):.4f}")
            print(f"RMSE: {np.sqrt(np.mean(np.array(test_errors)**2)):.4f}")
        else:
            print(f"Final test predictions: {len(test_predictions)} total (no ground truth available)")

    def save_step_test_results(self, test_predictions, output_dir, step_num):
        """Save test results for a specific step.
        
        Args:
            test_predictions (list): Test predictions for this step
            output_dir (str): Output directory
            step_num (int): Step number
        """
        if not test_predictions:
            return
        
        # Save detailed predictions for this step
        predictions_path = os.path.join(output_dir, f"step_{step_num}_test_predictions.json")
        with open(predictions_path, 'w', encoding='utf-8') as f:
            json.dump(test_predictions, f, indent=2, ensure_ascii=False)
        
        # Create and save step test summary
        predictions_with_gt = [p for p in test_predictions if p['ground_truth'] is not None]
        if predictions_with_gt:
            test_errors = [p['error'] for p in predictions_with_gt]
            
            step_test_summary = {
                "step_info": {
                    "step_number": step_num,
                    "approach": f"sequential_step_{step_num}",
                    "total_predictions": len(test_predictions),
                    "predictions_with_ground_truth": len(predictions_with_gt)
                },
                "performance": {
                    "mean_absolute_error": float(np.mean(test_errors)),
                    "median_absolute_error": float(np.median(test_errors)),
                    "rmse": float(np.sqrt(np.mean(np.array(test_errors)**2))),
                    "min_error": float(np.min(test_errors)),
                    "max_error": float(np.max(test_errors)),
                    "std_error": float(np.std(test_errors))
                }
            }
            
            # Save step test summary
            summary_path = os.path.join(output_dir, f"step_{step_num}_test_summary.json")
            with open(summary_path, 'w', encoding='utf-8') as f:
                json.dump(step_test_summary, f, indent=2, ensure_ascii=False)
            
            print(f"Step {step_num} test results saved: MAE={np.mean(test_errors):.4f}")

    def save_user_results(self, user_result, output_dir):
        filename = f"user_{user_result['user_id']}_sequential.json"
        filepath = os.path.join(output_dir, filename)
        
        # Save to JSON file
        with open(filepath, 'w', encoding='utf-8') as f:
            json.dump(user_result, f, indent=2, ensure_ascii=False)
    
    def save_batch_summary_with_step_predictions(self, results, output_dir):
        """Save batch processing summary including step-wise prediction performance.
        
        Args:
            results (list): List of user results
            output_dir (str): Directory to save the summary
        """
        if not results:
            return
        
        # Calculate overall statistics
        all_errors = []
        all_steps = []
        total_refinements = 0
        steps_improved = 0
        all_step_prediction_errors = []
        
        for result in results:
            all_errors.extend(result['sequential_errors'])
            all_steps.append(len(result['review_steps']))
            total_refinements += result['overall_summary']['total_refinements_performed']
            steps_improved += result['overall_summary']['steps_improved_by_refinement']
            all_step_prediction_errors.extend([pred['error'] for pred in result['step_wise_predictions']])
        
        summary = {
            "experiment_info": {
                "model_name": self.model_name,
                "total_users": len(results),
                "processing_date": pd.Timestamp.now().isoformat(),
                "max_refinements_per_step": self.max_refinements,
                "max_reviews_to_use": self.max_reviews_to_use,
                "approach": "sequential_step_by_step_prediction_and_updating"
            },
            "overall_performance": {
                "mean_error": float(np.mean(all_errors)),
                "median_error": float(np.median(all_errors)),
                "std_error": float(np.std(all_errors)),
                "min_error": float(np.min(all_errors)),
                "max_error": float(np.max(all_errors))
            },
            "step_wise_prediction_performance": {
                "mean_error": float(np.mean(all_step_prediction_errors)) if all_step_prediction_errors else 0,
                "median_error": float(np.median(all_step_prediction_errors)) if all_step_prediction_errors else 0,
                "std_error": float(np.std(all_step_prediction_errors)) if all_step_prediction_errors else 0,
                "min_error": float(np.min(all_step_prediction_errors)) if all_step_prediction_errors else 0,
                "max_error": float(np.max(all_step_prediction_errors)) if all_step_prediction_errors else 0,
                "total_predictions": len(all_step_prediction_errors)
            },
            "sequential_analysis": {
                "mean_reviews_per_user": float(np.mean(all_steps)),
                "median_reviews_per_user": float(np.median(all_steps)),
                "total_processing_steps": sum(all_steps),
                "total_refinements_performed": total_refinements,
                "total_steps_improved_by_refinement": steps_improved,
                "refinement_effectiveness_rate": steps_improved / sum(all_steps) if sum(all_steps) > 0 else 0
            },
            "user_summaries": []
        }
        
        # Add individual user summaries
        for result in results:
            user_step_predictions = [pred['error'] for pred in result['step_wise_predictions']]
            user_summary = {
                "user_id": result['user_id'],
                "total_reviews": result['total_reviews'],
                "mean_error": result['overall_summary']['mean_error'],
                "min_error": result['overall_summary']['min_error'],
                "max_error": result['overall_summary']['max_error'],
                "total_refinements": result['overall_summary']['total_refinements_performed'],
                "steps_improved": result['overall_summary']['steps_improved_by_refinement'],
                "step_prediction_mean_error": float(np.mean(user_step_predictions)) if user_step_predictions else 0,
                "total_step_predictions": len(user_step_predictions)
            }
            summary["user_summaries"].append(user_summary)
        
        # Save summary to JSON
        summary_path = os.path.join(output_dir, "sequential_with_step_predictions_summary.json")
        with open(summary_path, 'w', encoding='utf-8') as f:
            json.dump(summary, f, indent=2, ensure_ascii=False)
        
        print(f"Sequential batch summary with step predictions saved to: {summary_path}")
        print(f"Overall training mean error: {summary['overall_performance']['mean_error']:.4f}")
        print(f"Step-wise prediction mean error: {summary['step_wise_prediction_performance']['mean_error']:.4f}")
        print(f"Total refinements performed: {summary['sequential_analysis']['total_refinements_performed']}")
        print(f"Refinement effectiveness rate: {summary['sequential_analysis']['refinement_effectiveness_rate']:.2%}")
        
        return summary
    
    def run_full_sequential_pipeline(self, data, test_df, save_results=True):
        print("=== SEQUENTIAL PROFILE GENERATION WITH FINAL TESTING ===")
        user_results, final_test_predictions = self.process_all_users_sequential(data, test_df, save_results=save_results)
        
        # NEW: Evaluate retroactive improvement
        retroactive_results = self.evaluate_retroactive_improvement(user_results)
        
        # NEW: Evaluate Review[0] → Review[1] improvement specifically (if enabled)
        review0_to_review1_results = None
        if self.evaluate_review0_to_review1:
            review0_to_review1_results = self.evaluate_review0_to_review1_improvement(user_results)
        
        if save_results:
            output_dir = self.create_output_directory()
            
            # Save retroactive improvement results
            if retroactive_results:
                self.save_retroactive_improvement_results(retroactive_results, output_dir)
            
            # Save Review[0] → Review[1] results
            if review0_to_review1_results:
                self.save_review0_to_review1_results(review0_to_review1_results, output_dir)
            
            # Print comprehensive results summary
            print(f"\n=== RESULTS SUMMARY ===")
            print(f"📁 Output Directory: {output_dir}")
            print(f"📊 Results Structure:")
            print(f"   ├── sequential_with_step_predictions_summary.json  (Overall experiment summary)")
            print(f"   ├── final_test_predictions.json                   (Final test predictions)")
            print(f"   ├── final_test_summary.json                      (Final test performance)")
            print(f"   ├── retroactive_improvement_evaluation.json       (Retroactive improvement analysis)")
            print(f"   ├── review0_to_review1_evaluation.json            (Review[0] → Review[1] analysis)")
            print(f"   └── user_{{id}}_sequential.json                     (Individual user results with step predictions)")
            print(f"📈 Processed: {len(user_results)} users with step-by-step prediction and final testing")
            
            if user_results:
                all_errors = []
                for result in user_results:
                    all_errors.extend(result['sequential_errors'])
                print(f"🎯 Training Performance: {np.mean(all_errors):.4f} mean error")
                
                # Show step-wise prediction performance
                all_step_prediction_errors = []
                for result in user_results:
                    all_step_prediction_errors.extend([pred['error'] for pred in result['step_wise_predictions']])
                if all_step_prediction_errors:
                    print(f"🎯 Step-wise Prediction Performance: {np.mean(all_step_prediction_errors):.4f} mean error")
                
                # Show final test performance
                if final_test_predictions:
                    test_errors = [p['error'] for p in final_test_predictions if p['error'] is not None]
                    if test_errors:
                        print(f"🎯 Final Test Performance: {np.mean(test_errors):.4f} mean error ({len(test_errors)} predictions)")
        
        return user_results, final_test_predictions, retroactive_results, review0_to_review1_results

    def save_consolidated_test_summary(self, user_results, output_dir):
        """Save consolidated summary of all step-wise test results.
        
        Args:
            user_results (list): List of user results with step-wise test data
            output_dir (str): Output directory
        """
        if not user_results or not user_results[0]['step_wise_test_results']:
            return
        
        # Calculate step-wise performance across all users
        max_steps = max(len(result['step_wise_test_results']) for result in user_results if result['step_wise_test_results'])
        
        step_wise_performance = []
        for step in range(max_steps):
            step_data = {
                'step': step + 1,
                'users_with_data': 0,
                'total_predictions': 0,
                'all_errors': []
            }
            
            for result in user_results:
                if step < len(result['step_wise_test_results']):
                    step_result = result['step_wise_test_results'][step]
                    step_data['users_with_data'] += 1
                    step_data['total_predictions'] += step_result['num_test_predictions']
                    
                    # Collect all errors for this step
                    for pred in step_result['test_predictions']:
                        if pred['error'] is not None:
                            step_data['all_errors'].append(pred['error'])
            
            # Calculate performance metrics
            if step_data['all_errors']:
                step_performance = {
                    'step': step + 1,
                    'users_with_data': step_data['users_with_data'],
                    'total_predictions': step_data['total_predictions'],
                    'mean_absolute_error': float(np.mean(step_data['all_errors'])),
                    'median_absolute_error': float(np.median(step_data['all_errors'])),
                    'rmse': float(np.sqrt(np.mean(np.array(step_data['all_errors'])**2))),
                    'min_error': float(np.min(step_data['all_errors'])),
                    'max_error': float(np.max(step_data['all_errors'])),
                    'std_error': float(np.std(step_data['all_errors']))
                }
                step_wise_performance.append(step_performance)
        
        # Create consolidated summary
        consolidated_summary = {
            "experiment_info": {
                "model_name": self.model_name,
                "total_users": len(user_results),
                "max_steps": max_steps,
                "processing_date": pd.Timestamp.now().isoformat(),
                "approach": "sequential_step_by_step_testing"
            },
            "step_wise_performance": step_wise_performance,
            "performance_progression": {
                "steps": [p['step'] for p in step_wise_performance],
                "mean_errors": [p['mean_absolute_error'] for p in step_wise_performance],
                "rmse_values": [p['rmse'] for p in step_wise_performance]
            }
        }
        
        # Save consolidated summary
        summary_path = os.path.join(output_dir, "consolidated_test_summary.json")
        with open(summary_path, 'w', encoding='utf-8') as f:
            json.dump(consolidated_summary, f, indent=2, ensure_ascii=False)
        
        print(f"Consolidated test summary saved to: {summary_path}")
        if step_wise_performance:
            print("Test performance progression:")
            for step_perf in step_wise_performance:
                print(f"  Step {step_perf['step']}: {step_perf['mean_absolute_error']:.4f} MAE ({step_perf['total_predictions']} predictions)")

    def evaluate_retroactive_improvement(self, user_results):
        """
        평가: 페르소나 업데이트의 retroactive improvement 측정
        
        각 step t에서:
        1. S_{t-1}로 W_{t-1} (이전 윈도우) 예측 → MAE_before
        2. S_t로 동일한 W_{t-1} 예측 → MAE_after  
        3. Improvement = MAE_before - MAE_after
        
        Args:
            user_results (list): User results from sequential processing
            
        Returns:
            dict: Retroactive improvement analysis
        """
        print("\n=== RETROACTIVE IMPROVEMENT EVALUATION ===")
        
        retroactive_results = {
            'user_improvements': [],
            'step_wise_improvements': {},
            'overall_statistics': {}
        }
        
        total_improvements = []
        step_improvements_by_step = {}
        
        for user_result in user_results:
            user_id = user_result['user_id']
            review_steps = user_result['review_steps']
            profile_list = user_result.get('profile_list', [])  # Original reviews
            
            if len(review_steps) < 2:
                continue  # Need at least 2 steps for comparison
            
            user_improvements = []
            
            # Evaluate each step from step 1 onwards (step 0 has no previous window)
            for step_idx in range(1, len(review_steps)):
                current_step = review_steps[step_idx]
                previous_step = review_steps[step_idx - 1]
                
                # Get profiles
                profile_before = previous_step['optimal_profile']  # S_{t-1}
                profile_after = current_step['optimal_profile']    # S_t
                
                # Get previous window W_{t-1}
                previous_window = self.get_previous_window(user_result, step_idx, window_size=3)
                
                if not previous_window:
                    continue
                
                # Evaluate retroactive improvement
                improvement_result = self.evaluate_step_retroactive_improvement(
                    step_idx, profile_before, profile_after, previous_window
                )
                
                if improvement_result:
                    user_improvements.append(improvement_result)
                    total_improvements.append(improvement_result['improvement'])
                    
                    # Track by step
                    step_key = f"step_{step_idx}"
                    if step_key not in step_improvements_by_step:
                        step_improvements_by_step[step_key] = []
                    step_improvements_by_step[step_key].append(improvement_result['improvement'])
            
            if user_improvements:
                user_summary = {
                    'user_id': user_id,
                    'total_evaluations': len(user_improvements),
                    'mean_improvement': float(np.mean([imp['improvement'] for imp in user_improvements])),
                    'mean_relative_improvement': float(np.mean([imp['relative_improvement'] for imp in user_improvements if imp['relative_improvement'] is not None])),
                    'improvements_by_step': user_improvements
                }
                retroactive_results['user_improvements'].append(user_summary)
        
        # Calculate step-wise statistics
        for step_key, improvements in step_improvements_by_step.items():
            retroactive_results['step_wise_improvements'][step_key] = {
                'count': len(improvements),
                'mean_improvement': float(np.mean(improvements)),
                'median_improvement': float(np.median(improvements)),
                'std_improvement': float(np.std(improvements)),
                'positive_improvements': len([imp for imp in improvements if imp > 0]),
                'negative_improvements': len([imp for imp in improvements if imp < 0]),
                'improvement_rate': len([imp for imp in improvements if imp > 0]) / len(improvements) if improvements else 0
            }
        
        # Calculate overall statistics
        if total_improvements:
            retroactive_results['overall_statistics'] = {
                'total_evaluations': len(total_improvements),
                'mean_improvement': float(np.mean(total_improvements)),
                'median_improvement': float(np.median(total_improvements)),
                'std_improvement': float(np.std(total_improvements)),
                'positive_improvements': len([imp for imp in total_improvements if imp > 0]),
                'negative_improvements': len([imp for imp in total_improvements if imp < 0]),
                'improvement_rate': len([imp for imp in total_improvements if imp > 0]) / len(total_improvements),
                'mean_absolute_improvement': float(np.mean([abs(imp) for imp in total_improvements]))
            }
        
        return retroactive_results

    def get_previous_window(self, user_result, current_step, window_size=3):
        """
        이전 시간 윈도우 W_{t-1} 정의
        
        Args:
            user_result (dict): User result data
            current_step (int): Current step index
            window_size (int): Size of the window
            
        Returns:
            list: Previous window reviews with ground truth
        """
        review_steps = user_result['review_steps']
        
        if current_step <= 0:
            return []
        
        # Get previous window (최근 window_size개의 이전 reviews)
        start_idx = max(0, current_step - window_size)
        end_idx = current_step
        
        previous_window = []
        for step_idx in range(start_idx, end_idx):
            if step_idx < len(review_steps):
                step_data = review_steps[step_idx]
                previous_window.append({
                    'review_text': step_data['review_text'],
                    'ground_truth': step_data['ground_truth'],
                    'step_index': step_idx
                })
        
        return previous_window

    def evaluate_step_retroactive_improvement(self, step_t, profile_before, profile_after, previous_window):
        """
        특정 step에서의 retroactive improvement 평가
        
        Args:
            step_t (int): Current step
            profile_before (str): S_{t-1} (업데이트 이전 프로필)
            profile_after (str): S_t (업데이트 이후 프로필)  
            previous_window (list): W_{t-1} (이전 윈도우 리뷰들)
        
        Returns:
            dict: Improvement evaluation result
        """
        if not previous_window:
            return None
        
        try:
            # Extract reviews and ground truths
            reviews = [item['review_text'] for item in previous_window]
            ground_truths = [item['ground_truth'] for item in previous_window]
            
            # Predict with profile_before (S_{t-1})
            predictions_before = self.predict_ratings_batch([profile_before] * len(reviews), reviews)
            errors_before = [abs(pred['rating'] - gt) for pred, gt in zip(predictions_before, ground_truths)]
            mae_before = np.mean(errors_before)
            
            # Predict with profile_after (S_t)
            predictions_after = self.predict_ratings_batch([profile_after] * len(reviews), reviews)
            errors_after = [abs(pred['rating'] - gt) for pred, gt in zip(predictions_after, ground_truths)]
            mae_after = np.mean(errors_after)
            
            # Calculate improvement
            improvement = mae_before - mae_after
            relative_improvement = improvement / mae_before if mae_before > 0 else None
            
            return {
                'step': step_t,
                'window_size': len(previous_window),
                'mae_before': float(mae_before),
                'mae_after': float(mae_after),
                'improvement': float(improvement),
                'relative_improvement': float(relative_improvement) if relative_improvement is not None else None,
                'window_details': previous_window
            }
            
        except Exception as e:
            print(f"Error evaluating retroactive improvement for step {step_t}: {e}")
            return None

    def save_retroactive_improvement_results(self, retroactive_results, output_dir):
        """
        Save retroactive improvement evaluation results
        
        Args:
            retroactive_results (dict): Retroactive improvement results
            output_dir (str): Output directory
        """
        if not retroactive_results:
            return
        
        # Save detailed results
        results_path = os.path.join(output_dir, "retroactive_improvement_evaluation.json")
        with open(results_path, 'w', encoding='utf-8') as f:
            json.dump(retroactive_results, f, indent=2, ensure_ascii=False)
        
        print(f"Retroactive improvement results saved to: {results_path}")
        
        # Print summary
        overall_stats = retroactive_results.get('overall_statistics', {})
        if overall_stats:
            print(f"\n📊 RETROACTIVE IMPROVEMENT SUMMARY:")
            print(f"   • Total evaluations: {overall_stats['total_evaluations']}")
            print(f"   • Mean improvement: {overall_stats['mean_improvement']:.4f}")
            print(f"   • Improvement rate: {overall_stats['improvement_rate']:.2%}")
            print(f"   • Positive improvements: {overall_stats['positive_improvements']}")
            print(f"   • Negative improvements: {overall_stats['negative_improvements']}")
        
        # Print step-wise summary
        step_wise = retroactive_results.get('step_wise_improvements', {})
        if step_wise:
            print(f"\n📈 STEP-WISE IMPROVEMENT:")
            for step_key, stats in step_wise.items():
                print(f"   • {step_key}: {stats['mean_improvement']:.4f} (rate: {stats['improvement_rate']:.2%})")

    def evaluate_review0_to_review1_improvement(self, user_results):
        """
        특별히 Review[0] → Review[1] 전환만 평가하는 메서드
        
        Step 0: Review[0] → 초기 프로필 S_0 생성
        Step 1: Review[1] → 업데이트된 프로필 S_1 생성
        평가: S_0 vs S_1로 Review[0] 예측 성능 비교
        
        Args:
            user_results (list): User results from sequential processing
            
        Returns:
            dict: Review[0] → Review[1] improvement analysis
        """
        print("\n=== REVIEW[0] → REVIEW[1] IMPROVEMENT EVALUATION ===")
        
        evaluation_results = {
            'user_improvements': [],
            'overall_statistics': {},
            'evaluation_type': 'review0_to_review1_transition'
        }
        
        valid_improvements = []
        
        for user_result in user_results:
            user_id = user_result['user_id']
            review_steps = user_result['review_steps']
            
            # Step 0과 Step 1이 모두 있는지 확인
            if len(review_steps) < 2:
                continue
            
            step_0 = review_steps[0]  # Review[0] 처리 결과
            step_1 = review_steps[1]  # Review[1] 처리 결과
            
            # 프로필 가져오기
            profile_s0 = step_0['optimal_profile']  # Review[0] 기반 프로필
            profile_s1 = step_1['optimal_profile']  # Review[1] 기반 프로필
            
            # Review[0] 데이터
            review_0_text = step_0['review_text']
            review_0_ground_truth = step_0['ground_truth']
            
            try:
                # S_0로 Review[0] 예측
                predictions_s0 = self.predict_ratings_batch([profile_s0], [review_0_text])
                mae_with_s0 = abs(predictions_s0[0]['rating'] - review_0_ground_truth)
                
                # S_1로 Review[0] 예측  
                predictions_s1 = self.predict_ratings_batch([profile_s1], [review_0_text])
                mae_with_s1 = abs(predictions_s1[0]['rating'] - review_0_ground_truth)
                
                # 개선도 계산
                improvement = mae_with_s0 - mae_with_s1
                relative_improvement = improvement / mae_with_s0 if mae_with_s0 > 0 else None
                
                user_improvement = {
                    'user_id': user_id,
                    'review_0_text': review_0_text,
                    'review_0_ground_truth': review_0_ground_truth,
                    'mae_with_s0': float(mae_with_s0),
                    'mae_with_s1': float(mae_with_s1),
                    'improvement': float(improvement),
                    'relative_improvement': float(relative_improvement) if relative_improvement is not None else None,
                    'prediction_s0': {
                        'rating': predictions_s0[0]['rating'],
                        'explanation': predictions_s0[0]['explanation']
                    },
                    'prediction_s1': {
                        'rating': predictions_s1[0]['rating'], 
                        'explanation': predictions_s1[0]['explanation']
                    },
                    'profile_s0': profile_s0,
                    'profile_s1': profile_s1
                }
                
                evaluation_results['user_improvements'].append(user_improvement)
                valid_improvements.append(improvement)
                
            except Exception as e:
                print(f"Error evaluating user {user_id}: {e}")
                continue
        
        # 전체 통계 계산
        if valid_improvements:
            evaluation_results['overall_statistics'] = {
                'total_users_evaluated': len(valid_improvements),
                'mean_improvement': float(np.mean(valid_improvements)),
                'median_improvement': float(np.median(valid_improvements)),
                'std_improvement': float(np.std(valid_improvements)),
                'min_improvement': float(np.min(valid_improvements)),
                'max_improvement': float(np.max(valid_improvements)),
                'positive_improvements': len([imp for imp in valid_improvements if imp > 0]),
                'negative_improvements': len([imp for imp in valid_improvements if imp < 0]),
                'zero_improvements': len([imp for imp in valid_improvements if imp == 0]),
                'improvement_rate': len([imp for imp in valid_improvements if imp > 0]) / len(valid_improvements),
                'mean_absolute_improvement': float(np.mean([abs(imp) for imp in valid_improvements]))
            }
        
        return evaluation_results

    def save_review0_to_review1_results(self, evaluation_results, output_dir):
        """
        Save Review[0] → Review[1] evaluation results
        
        Args:
            evaluation_results (dict): Evaluation results
            output_dir (str): Output directory
        """
        if not evaluation_results:
            return
        
        # Save detailed results
        results_path = os.path.join(output_dir, "review0_to_review1_evaluation.json")
        with open(results_path, 'w', encoding='utf-8') as f:
            json.dump(evaluation_results, f, indent=2, ensure_ascii=False)
        
        print(f"Review[0] → Review[1] evaluation results saved to: {results_path}")
        
        # Print summary
        overall_stats = evaluation_results.get('overall_statistics', {})
        if overall_stats:
            print(f"\n📊 REVIEW[0] → REVIEW[1] IMPROVEMENT SUMMARY:")
            print(f"   • Total users evaluated: {overall_stats['total_users_evaluated']}")
            print(f"   • Mean improvement: {overall_stats['mean_improvement']:.4f}")
            print(f"   • Improvement rate: {overall_stats['improvement_rate']:.2%}")
            print(f"   • Positive improvements: {overall_stats['positive_improvements']}")
            print(f"   • Negative improvements: {overall_stats['negative_improvements']}")
            print(f"   • Zero improvements: {overall_stats['zero_improvements']}")
            print(f"   • Min improvement: {overall_stats['min_improvement']:.4f}")
            print(f"   • Max improvement: {overall_stats['max_improvement']:.4f}")


def main():
    parser = argparse.ArgumentParser(description="Sequential TPB Profile System for rating prediction and refinement")
    
    parser.add_argument(
        "--model_name", 
        type=str, 
        default="meta-llama/Llama-3.1-8B-Instruct",
        help="Name of the LLM model to use (default: meta-llama/Llama-3.2-3B-Instruct)"
    )
    
    parser.add_argument(
        "--max_refinements", 
        type=int, 
        default=5,
        help="Number of refinement iterations per review step (default: 5)"
    )
    
    parser.add_argument(
        "--tensor_parallel_size", 
        type=int, 
        default=2,
        help="Number of GPUs for tensor parallelism (default: 2)"
    )
    
    parser.add_argument(
        "--batch_size", 
        type=int, 
        default=64,
        help="Batch size for processing (not used in sequential mode, kept for compatibility) (default: 32)"
    )
    
    parser.add_argument(
        "--max_retries", 
        type=int, 
        default=3,
        help="Maximum number of retries for failed operations (default: 3)"
    )
    
    parser.add_argument(
        "--error_threshold", 
        type=float, 
        default=0.1,
        help="Error threshold for early stopping in refinement (default: 0.1)"
    )
    
    parser.add_argument(
        "--max_reviews_to_use", 
        type=int, 
        default=4,
        help="Maximum number of recent reviews to use per user. If not specified, use all reviews (default: 4)"
    )
    
    parser.add_argument(
        "--retroactive_window_size", 
        type=int, 
        default=3,
        help="Size of the previous window for retroactive improvement evaluation (default: 3)"
    )
    
    parser.add_argument(
        "--evaluate_review0_to_review1", 
        action='store_true',
        help="Enable Review[0] → Review[1] transition evaluation"
    )
    
    args = parser.parse_args()
    
    # Initialize system with provided arguments
    system = SequentialTPBProfileSystem(
        model_name=args.model_name,
        tensor_parallel_size=args.tensor_parallel_size,
        max_refinements=args.max_refinements,
        error_threshold=args.error_threshold,
        batch_size=args.batch_size,
        max_retries=args.max_retries,
        max_reviews_to_use=args.max_reviews_to_use,
        evaluate_review0_to_review1=args.evaluate_review0_to_review1
    )

    # Load data
    data, answer, test_df = system.load_data()
    
    # Run sequential pipeline
    user_results, final_test_predictions, retroactive_results, review0_to_review1_results = system.run_full_sequential_pipeline(
        data=data, 
        test_df=test_df,
        save_results=True
    )


if __name__ == "__main__":
    main() 