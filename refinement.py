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
    # attitude: str
    subjective_norm: str
    perceived_behavioral_control: str

class Rating(BaseModel):
    explanation: str
    rating: int

# Prompt Templates
PROFILE_GENERATE_PROMPT = '''You are highly skilled at role-playing. Imagine that you are a top-tier user-profiling expert.
Your goal is to:
- generate a Theory of Planned Behavior (TPB)–based profile of the user.

# General Task Description
The user's past data is provided. This past data consists of reviews the user previously wrote about a specific product.
- Past data [review]: {history}

# Task Instructions
Your task is to take the [review] as input and create a TPB-based profile of the user.
- The Theory of Planned Behavior is designed to explain and predict human behavior.
- The user's profile must be composed of the main TPB components. Read each component's definition carefully and populate it with information drawn from the user's past data.
- Please write the profile solely with "Subjective norm", "Perceived Behavioral Control" presented in narrative form.
- Do not generate any other components (Attitude) under any circumstances.

# Profile components:
- Subjective norm
    - Definition: The social pressure the user perceives to perform or not perform the behavior.
- Perceived Behavioral Control
    - Definition: The user's perception of how easy or difficult it is to perform the behavior, reflecting past experience as well as anticipated 

First, you must develop your reasoning according to [Profiler Thought]. Follow the step-by-step guide below, and write your response in JSON format using the specified field names.

# Profiler Thought
1. Understand what information is contained in [review].
2. Identify which parts of [review] map to the TPB profile components.
3. Write the profile. Do not change the names of the profile components.
4. Each component must not exceed two sentences.

# Output Format
Respond in the following JSON format:
{{
  "subjective_norm": "...",
  "perceived_behavioral_control": "..."
}}

Start the profiling
Begin the profiling task now! Strictly follow [Task Instructions] and output your response in JSON format.'''

RATING_PROMPT = '''You are highly skilled at role-playing. Imagine you are an expert rating predictor.
Your goal is:
- To predict a rating between 1.0 and 5.0 (integer) based on the user profile and review content.

# General Task Description
You will be provided with the following information:
- User's Theory of Planned Behavior-based profile [profile]: {profile}
- A specific user review [review]: {review}

# Task Instruction
Your task is to understand the user based on the provided [profile] and predict what rating they would give to the [review]. You must first structure your thinking according to the [Predictor Thought] steps below. Follow the step-by-step guide carefully, and format your response as JSON, using the exact field names provided.

# Predictor Thought:
1. **Profile Analysis**: Understand the provided [profile].
2. **Analysis of Component Relationships**: Consider the relationships between components based on TPB theory. 
- **Attitude**: How positively or negatively the user feels about the subject matter of the review. A more favorable attitude generally leads to a higher rating.  
- **Subjective Norm**: The social pressure or expectation the user might feel based on others' opinions. If many people around the user (or a broader social trend) seem to approve of or enjoy the product/service/content, the user may be inclined to give a higher rating to align with these social norms.  
- **Perceived Behavioral Control**: The user's perception of how easy or difficult it is to engage with the product/service/content. If the user perceives few barriers (e.g., it's convenient, affordable, or accessible), they may have a more positive overall experience, resulting in a higher rating.  
According to the theory, if the user's attitude toward the behavior is favorable, subjective norms are positive, and perceived behavioral control is high, the user's intention to perform a certain behavior (in this case, giving a higher rating) becomes stronger.
3. **Review Analysis**: Carefully examine the context, tone, and content of the review to identify elements influencing the rating.
4. **Prediction**: Integrate insights from the profile and review analysis to predict the most likely rating, expressed as a **integer** between **1 and 5**.
5. **Explanation**: Clearly explain the reasoning behind your prediction in the [explanation] field.

# Output Format
Provide your response in the following JSON format:
{{ 
    "explanation": "...", 
    "rating": "..."
}}

# Start the prediction
Now, begin the rating prediction task! Follow the [Task Instruction] **strictly**, and ensure your response is provided in the JSON format specified.'''

REFINEMENT_PROMPT = '''You are highly skilled at role-playing. Imagine that you are a top-tier refinement expert.  
Your goal is to:  
- Refinement the user's TPB-based profile.

# General Task Description
The user's past data is provided. This past data consists of reviews the user previously wrote about a specific product.  
- Past data [review]: {history}  
- Rating attached to the review [ground truth]: {gt}  
- User's Theory of Planned Behavior-based profile [profile]: {profile}  
- Predicted rating based on the profile [prediction]: {pred}  
- Basis for the predicted rating [explanation]: {explanation}

# Task Instructions
Your task is to refine the TPB-based [profile] to reduce the discrepancy between [prediction] and [ground truth] based on the grounds provided in [explanation].  
First, you must develop your thinking as specified in [Refiner Thought]. Follow the step-by-step guide below, and write your response in JSON format using the specified field names.

# Refiner Thought
1. Understand how the prediction deviated from the ground truth by comparing [prediction] and [ground truth].  
2. Identify which aspects of the [profile] might have contributed to this discrepancy based on [explanation].  
3. Decide on the direction of refinement.  
   - **[prediction] > [ground truth]**:  
     - The user's attitude may have been overestimated, so soften positive expressions or incorporate more negative/neutral cues.  
     - Check whether social pressure (Subjective Norm) or perceived behavioral control (PBC) has been described higher than in reality, and modestly adjust them if necessary.  
   - **[prediction] < [ground truth]**:  
     - The user's attitude may have been underestimated, so emphasize positive experiences and satisfaction factors.  
     - Strengthen the surrounding positive influence (Subjective Norm) or the perceived control (PBC) derived from successful experiences, adding grounds for the user to give a higher rating.  
4. Do not include exact numeric values ([ground truth]) in the refined [profile].  
5. Each component of the refined [profile] must not exceed two sentences.

# Output Format
Respond in the following JSON format:
{{
  "subjective_norm": "...",
  "perceived_behavioral_control": "..."
}}

# Start the Refinement
Now begin your Refinement task! You should format your response strictly following the [Task Instructions]. Output the result in JSON format.'''


class TPBProfileSystem:    
    def __init__(self, model_name="meta-llama/Llama-3.2-3B-Instruct", tensor_parallel_size=2, 
                 max_refinements=5, error_threshold=0.5, force_all_refinements=False, batch_size=32, max_retries=3):
        self.model_name = model_name
        self.model_filename = model_name.replace("/", "_").replace("-", "_").replace(":", "_")
        self.max_refinements = max_refinements
        self.error_threshold = error_threshold
        self.force_all_refinements = force_all_refinements
        self.batch_size = batch_size
        self.max_retries = max_retries
        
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
        """Create output directory for saving results.
        
        Returns:
            str: Path to the output directory
        """
        # Create folder name based on model and refinement count
        folder_name = f"{self.model_filename}_ref{self.max_refinements}"
        output_dir = f"./refinement/{folder_name}"
        os.makedirs(output_dir, exist_ok=True)
        return output_dir
    
    def save_user_results(self, user_result, output_dir):
        """Save individual user results to JSON file.
        
        Args:
            user_result (dict): Result dictionary from process_batch
            output_dir (str): Directory to save the results
        """
        filename = f"user_{user_result['user_idx']}.json"
        filepath = os.path.join(output_dir, filename)
        
        # Create comprehensive results structure
        save_data = {
            "user_info": {
                "user_idx": user_result['user_idx'],
                "review": user_result['review'],
                "ground_truth": user_result['ground_truth']
            },
            "optimal_result": {
                "optimal_profile": user_result['optimal_profile'],
                "optimal_prediction": user_result['optimal_prediction'],
                "optimal_error": user_result['optimal_error'],
                "optimal_refinement_step": user_result['optimal_refinement_step']
            },
            "prediction_history": [],
            "summary": {
                "total_refinements": user_result['total_refinements'],
                "final_error": user_result['final_error'],
                "initial_error": user_result['all_errors'][0],
                "error_improvement": user_result['all_errors'][0] - user_result['final_error'],
                "all_errors": user_result['all_errors']
            }
        }
        
        # Add all prediction steps
        for i, (profile, prediction, error) in enumerate(zip(
            user_result['all_profiles'], 
            user_result['all_predictions'], 
            user_result['all_errors']
        )):
            step_type = "initial_prediction" if i == 0 else "refinement"
            prediction_step = {
                "step": i,
                "step_type": step_type,
                "profile": profile,
                "prediction": prediction,
                "error": error,
                "is_optimal": (i == user_result['optimal_refinement_step'])
            }
            save_data["prediction_history"].append(prediction_step)
        
        # Add refinement steps with error reductions
        refinement_steps = []
        for refinement in user_result['refinement_history']:
            refinement_step = {
                "step": refinement['iteration'],
                "step_type": "refinement",
                "profile": refinement['refined_profile'],
                "prediction": refinement['refined_prediction'],
                "error": refinement['new_error'],
                "previous_error": refinement['previous_error'],
                "error_reduction": refinement['previous_error'] - refinement['new_error']
            }
            refinement_steps.append(refinement_step)
        
        save_data["refinement_details"] = refinement_steps
        
        # Save to JSON file
        with open(filepath, 'w', encoding='utf-8') as f:
            json.dump(save_data, f, indent=2, ensure_ascii=False)
    
    def load_data(self, questions_path='./datasets/time_based_dev_questions.json',
                  outputs_path='./datasets/time_based_dev_outputs.json',
                  testset_path='./datasets/testset.csv'):
        """Load datasets.
        
        Args:
            questions_path (str): Path to questions JSON file
            outputs_path (str): Path to outputs JSON file  
            testset_path (str): Path to test CSV file
            
        Returns:
            tuple: (data, answer, test_df)
        """
        with open(questions_path, 'r') as f:
            data = json.load(f)
        with open(outputs_path, 'r') as f:
            answer = json.load(f)
        test_df = pd.read_csv(testset_path)
        
        return data, answer, test_df
    
    def generate_profiles_batch(self, histories):
        """Generate profiles for multiple users in batch with JSON parsing retry logic.
        
        Args:
            histories (list): List of review histories
            
        Returns:
            list: List of generated profiles
        """
        batch_prompts = []
        for history in histories:
            prompt = PROFILE_GENERATE_PROMPT.format(history=history)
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
    
    def _generate_single_profile_with_retry(self, history):
        """Generate a single profile with JSON parsing retry logic."""
        prompt = PROFILE_GENERATE_PROMPT.format(history=history)
        prompts = [{"role": "user", "content": prompt}]
        
        sampling_params = SamplingParams(
            guided_decoding=self.profile_guided_decoding_params, 
            temperature=0, 
            top_p=0.95, 
            max_tokens=1000
        )
        
        for attempt in range(self.max_retries):
            try:
                outputs = self.llm.chat(prompts, sampling_params, use_tqdm=False)
                profile_text = outputs[0].outputs[0].text
                # Validate JSON format
                ast.literal_eval(profile_text)
                return profile_text
            except (SyntaxError, ValueError) as e:
                print(f"JSON parsing error in profile generation attempt {attempt + 1}: {e}")
                if attempt < self.max_retries - 1:
                    continue
            except Exception as e:
                print(f"Non-parsing error in profile generation: {e}")
                break
        
        # Return default profile if all attempts fail
        return '{"attitude": "neutral attitude towards the product", "subjective_norm": "no clear social influence", "perceived_behavioral_control": "moderate control over usage"}'
    
    def predict_ratings_batch(self, profiles, reviews):
        """Predict ratings for multiple profile-review pairs in batch with JSON parsing retry logic.
        
        Args:
            profiles (list): List of user profiles
            reviews (list): List of reviews
            
        Returns:
            list: List of rating predictions
        """
        batch_prompts = []
        for profile, review in zip(profiles, reviews):
            prompt = RATING_PROMPT.format(profile=profile, review=review)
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
    
    def _predict_single_rating_with_retry(self, profile, review):
        """Predict a single rating with JSON parsing retry logic."""
        prompt = RATING_PROMPT.format(profile=profile, review=review)
        prompts = [{"role": "user", "content": prompt}]
        
        sampling_params = SamplingParams(
            guided_decoding=self.rating_guided_decoding_params, 
            temperature=0, 
            top_p=0.95, 
            max_tokens=1000
        )
        
        for attempt in range(self.max_retries):
            try:
                outputs = self.llm.chat(prompts, sampling_params, use_tqdm=False)
                rating_result = ast.literal_eval(outputs[0].outputs[0].text)
                return rating_result
            except (SyntaxError, ValueError) as e:
                print(f"JSON parsing error in rating prediction attempt {attempt + 1}: {e}")
                if attempt < self.max_retries - 1:
                    continue
            except Exception as e:
                print(f"Non-parsing error in rating prediction: {e}")
                break
        
        # Return default rating if all attempts fail
        return {"explanation": "Failed to generate prediction", "rating": 3.0}
    
    def refine_profiles_batch(self, histories, ground_truths, profiles, predictions, explanations):
        """Refine profiles for multiple users in batch with JSON parsing retry logic.
        
        Args:
            histories (list): List of review histories
            ground_truths (list): List of ground truth ratings
            profiles (list): List of current profiles
            predictions (list): List of predicted ratings
            explanations (list): List of prediction explanations
            
        Returns:
            list: List of refined profiles
        """
        batch_prompts = []
        for history, gt, profile, pred, explanation in zip(histories, ground_truths, profiles, predictions, explanations):
            prompt = REFINEMENT_PROMPT.format(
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
    
    def _refine_single_profile_with_retry(self, history, ground_truth, profile, prediction, explanation):
        """Refine a single profile with JSON parsing retry logic."""
        prompt = REFINEMENT_PROMPT.format(
            history=history,
            gt=ground_truth,
            profile=profile,
            pred=prediction,
            explanation=explanation
        )
        prompts = [{"role": "user", "content": prompt}]
        
        sampling_params = SamplingParams(
            guided_decoding=self.profile_guided_decoding_params, 
            temperature=0, 
            top_p=0.95, 
            max_tokens=1000
        )
        
        for attempt in range(self.max_retries):
            try:
                outputs = self.llm.chat(prompts, sampling_params, use_tqdm=False)
                refined_profile = outputs[0].outputs[0].text
                # Validate JSON format
                ast.literal_eval(refined_profile)
                return refined_profile
            except (SyntaxError, ValueError) as e:
                print(f"JSON parsing error in profile refinement attempt {attempt + 1}: {e}")
                if attempt < self.max_retries - 1:
                    continue
            except Exception as e:
                print(f"Non-parsing error in profile refinement: {e}")
                break
        
        # Return original profile if all attempts fail
        return profile
    
    def process_batch(self, data, save_results=True):
        # Create output directory if saving results
        output_dir = None
        if save_results:
            output_dir = self.create_output_directory()
            print(f"Results will be saved to: {output_dir}")
        
        # Prepare user data
        user_ids = [row['id'] for row in data]
        reviews = [row['profile'][-1]['text'] for row in data]
        ground_truths = [float(row['profile'][-1]['score']) for row in data]
        
        print(f"Processing {len(data)} users with batch size {self.batch_size}")
        
        # Track all profiles and errors for each user
        user_profiles_history = {user_id: [] for user_id in user_ids}
        user_errors_history = {user_id: [] for user_id in user_ids}
        user_predictions_history = {user_id: [] for user_id in user_ids}
        
        # Step 1: Generate initial profiles (batch processing)
        print("Step 1: Generating initial profiles...")
        all_initial_profiles = []
        
        for i in tqdm(range(0, len(reviews), self.batch_size), desc="Generating initial profiles"):
            batch_reviews = reviews[i:i + self.batch_size]
            batch_profiles = self.generate_profiles_batch(batch_reviews)
            all_initial_profiles.extend(batch_profiles)
        
        # Step 2: Initial predictions (batch processing)
        print("Step 2: Making initial predictions...")
        all_initial_predictions = []
        
        for i in tqdm(range(0, len(all_initial_profiles), self.batch_size), desc="Making initial predictions"):
            batch_profiles = all_initial_profiles[i:i + self.batch_size]
            batch_reviews = reviews[i:i + self.batch_size]
            batch_predictions = self.predict_ratings_batch(batch_profiles, batch_reviews)
            all_initial_predictions.extend(batch_predictions)
        
        # Store initial results
        for i, user_id in enumerate(user_ids):
            initial_profile = all_initial_profiles[i]
            initial_prediction = all_initial_predictions[i]
            initial_error = abs(initial_prediction['rating'] - ground_truths[i])
            
            user_profiles_history[user_id].append(initial_profile)
            user_predictions_history[user_id].append(initial_prediction)
            user_errors_history[user_id].append(initial_error)
        
        # Current profiles for refinement
        current_profiles = all_initial_profiles.copy()
        current_predictions = all_initial_predictions.copy()
        
        # Refinement loop
        for refinement_step in range(self.max_refinements):
            print(f"Step {refinement_step + 3}: Refinement round {refinement_step + 1}...")
            
            # Refine profiles (batch processing)
            all_refined_profiles = []
            for i in tqdm(range(0, len(current_profiles), self.batch_size), desc=f"Refinement {refinement_step + 1}"):
                batch_size_actual = min(self.batch_size, len(current_profiles) - i)
                
                batch_histories = reviews[i:i + batch_size_actual]
                batch_ground_truths = ground_truths[i:i + batch_size_actual]
                batch_profiles = current_profiles[i:i + batch_size_actual]
                batch_predictions = [pred['rating'] for pred in current_predictions[i:i + batch_size_actual]]
                batch_explanations = [pred['explanation'] for pred in current_predictions[i:i + batch_size_actual]]
                
                refined_profiles = self.refine_profiles_batch(
                    batch_histories, batch_ground_truths, batch_profiles, 
                    batch_predictions, batch_explanations
                )
                all_refined_profiles.extend(refined_profiles)
            
            # Predict with refined profiles (batch processing)
            all_refined_predictions = []
            for i in tqdm(range(0, len(all_refined_profiles), self.batch_size), desc=f"Predictions after refinement {refinement_step + 1}"):
                batch_profiles = all_refined_profiles[i:i + self.batch_size]
                batch_reviews = reviews[i:i + self.batch_size]
                batch_predictions = self.predict_ratings_batch(batch_profiles, batch_reviews)
                all_refined_predictions.extend(batch_predictions)
            
            # Store refinement results
            for i, user_id in enumerate(user_ids):
                refined_profile = all_refined_profiles[i]
                refined_prediction = all_refined_predictions[i]
                refined_error = abs(refined_prediction['rating'] - ground_truths[i])
                
                user_profiles_history[user_id].append(refined_profile)
                user_predictions_history[user_id].append(refined_prediction)
                user_errors_history[user_id].append(refined_error)
            
            # Update current for next iteration
            current_profiles = all_refined_profiles
            current_predictions = all_refined_predictions
        
        # Find optimal profiles for each user
        print("Finding optimal profiles for each user...")
        results = []
        
        for i, user_id in enumerate(user_ids):
            user_errors = user_errors_history[user_id]
            optimal_step = user_errors.index(min(user_errors))
            
            optimal_profile = user_profiles_history[user_id][optimal_step]
            optimal_prediction = user_predictions_history[user_id][optimal_step]
            optimal_error = user_errors[optimal_step]
            
            # Create refinement history
            refinement_history = []
            for step in range(1, len(user_errors)):
                refinement_history.append({
                    'iteration': step,
                    'previous_error': user_errors[step - 1],
                    'new_error': user_errors[step],
                    'previous_profile': user_profiles_history[user_id][step - 1],
                    'refined_profile': user_profiles_history[user_id][step],
                    'previous_prediction': user_predictions_history[user_id][step - 1],
                    'refined_prediction': user_predictions_history[user_id][step]
                })
            
            user_result = {
                'user_idx': user_id,
                'review': reviews[i],
                'ground_truth': ground_truths[i],
                'initial_profile': user_profiles_history[user_id][0],
                'initial_prediction': user_predictions_history[user_id][0],
                'optimal_profile': optimal_profile,
                'optimal_prediction': optimal_prediction,
                'optimal_error': optimal_error,
                'optimal_refinement_step': optimal_step,
                'final_profile': optimal_profile,  # For compatibility
                'final_prediction': optimal_prediction,  # For compatibility
                'refinement_history': refinement_history,
                'total_refinements': self.max_refinements,
                'final_error': optimal_error,
                'all_errors': user_errors,
                'all_profiles': user_profiles_history[user_id],
                'all_predictions': user_predictions_history[user_id]
            }
            
            results.append(user_result)
            
            # Save individual user results
            if save_results:
                try:
                    self.save_user_results(user_result, output_dir)
                except Exception as e:
                    print(f"Error saving results for user {user_id}: {e}")
                    continue
        
        # Save batch summary
        if save_results and results:
            try:
                self.save_batch_summary(results, output_dir)
            except Exception as e:
                print(f"Error saving batch summary: {e}")
        
        return results
    
    def save_batch_summary(self, results, output_dir):
        successful_results = [r for r in results if r is not None]
        
        if not successful_results:
            return
        
        final_errors = [r['final_error'] for r in successful_results]
        initial_errors = [r['all_errors'][0] for r in successful_results]
        optimal_steps = [r['optimal_refinement_step'] for r in successful_results]
        total_refinements = [self.max_refinements for r in successful_results]
        error_improvements = [init - final for init, final in zip(initial_errors, final_errors)]
        
        summary = {
            "experiment_info": {
                "model_name": self.model_name,
                "total_users_attempted": len(results),
                "successful_users": len(successful_results),
                "processing_date": pd.Timestamp.now().isoformat(),
                "batch_size": self.batch_size,
                "max_refinements": self.max_refinements
            },
            "optimal_refinement_analysis": {
                "mean_optimal_step": float(np.mean(optimal_steps)),
                "median_optimal_step": float(np.median(optimal_steps)),
                "optimal_step_distribution": {
                    f"step_{i}": len([s for s in optimal_steps if s == i]) 
                    for i in range(self.max_refinements + 1)
                },
                "users_optimal_at_initial": len([s for s in optimal_steps if s == 0]),
                "users_optimal_after_refinement": len([s for s in optimal_steps if s > 0])
            },
            "performance_metrics": {
                "initial_performance": {
                    "mean_error": float(np.mean(initial_errors)),
                    "median_error": float(np.median(initial_errors)),
                    "std_error": float(np.std(initial_errors)),
                    "min_error": float(np.min(initial_errors)),
                    "max_error": float(np.max(initial_errors))
                },
                "optimal_performance": {
                    "mean_error": float(np.mean(final_errors)),
                    "median_error": float(np.median(final_errors)),
                    "std_error": float(np.std(final_errors)),
                    "min_error": float(np.min(final_errors)),
                    "max_error": float(np.max(final_errors))
                },
                "improvement": {
                    "mean_improvement": float(np.mean(error_improvements)),
                    "median_improvement": float(np.median(error_improvements)),
                    "users_improved": len([imp for imp in error_improvements if imp > 0]),
                    "users_degraded": len([imp for imp in error_improvements if imp < 0]),
                    "users_unchanged": len([imp for imp in error_improvements if imp == 0])
                }
            },
            "refinement_statistics": {
                "total_refinements_performed": self.max_refinements,
                "users_requiring_refinement": len([r for r in optimal_steps if r > 0]),
                "refinement_effectiveness": len([r for r in optimal_steps if r > 0]) / len(successful_results) if successful_results else 0
            }
        }
        
        # Save summary to JSON
        summary_path = os.path.join(output_dir, "batch_summary.json")
        with open(summary_path, 'w', encoding='utf-8') as f:
            json.dump(summary, f, indent=2, ensure_ascii=False)
        
        print(f"Batch summary saved to: {summary_path}")
    
    def predict_test_reviews(self, user_results, test_df):
        # Create mapping from user_idx to final profile and optimal step
        user_profiles = {}
        user_optimal_steps = {}
        
        for result in user_results:
            if result is not None:
                user_profiles[result['user_idx']] = result['final_profile']
                user_optimal_steps[result['user_idx']] = result['optimal_refinement_step']
        
        # Prepare batch data for test predictions
        batch_profiles = []
        batch_reviews = []
        batch_metadata = []
        
        print("Preparing test data for batch processing...")
        for idx, test_row in test_df.iterrows():
            user_id = str(test_row['id'])
            review_text = test_row['review']
            ground_truth = test_row['ground_truth']
            
            if user_id is not None and user_id in user_profiles:
                profile = user_profiles[user_id]
                optimal_step = user_optimal_steps[user_id]
                
                batch_profiles.append(profile)
                batch_reviews.append(review_text)
                batch_metadata.append({
                    'test_idx': idx,
                    'user_id': user_id,
                    'review': review_text,
                    'ground_truth': ground_truth,
                    'profile_used': profile,
                    'optimal_refinement_step': optimal_step,
                    'refinement_info': f"Step {optimal_step}" if optimal_step == 0 else f"After {optimal_step} refinements"
                })
        
        if not batch_profiles:
            print("No valid test data found for prediction.")
            return []
        
        print(f"Processing {len(batch_profiles)} test predictions in batches of {self.batch_size}...")
        
        # Batch processing for test predictions
        all_predictions = []
        
        for i in tqdm(range(0, len(batch_profiles), self.batch_size), desc="Test predictions"):
            batch_profiles_slice = batch_profiles[i:i + self.batch_size]
            batch_reviews_slice = batch_reviews[i:i + self.batch_size]
            
            try:
                batch_prediction_results = self.predict_ratings_batch(batch_profiles_slice, batch_reviews_slice)
                all_predictions.extend(batch_prediction_results)
            except Exception as e:
                print(f"Error in test prediction batch {i//self.batch_size + 1}: {e}")
                # Use default predictions for failed batch
                default_predictions = [{"explanation": "Failed to generate test prediction", "rating": 3.0}] * len(batch_profiles_slice)
                all_predictions.extend(default_predictions)
        
        # Combine predictions with metadata
        test_predictions = []
        for i, (metadata, prediction) in enumerate(zip(batch_metadata, all_predictions)):
            try:
                test_prediction = {
                    'test_idx': metadata['test_idx'],
                    'user_id': metadata['user_id'],
                    'review': metadata['review'],
                    'ground_truth': metadata['ground_truth'],
                    'predicted_rating': prediction['rating'],
                    'explanation': prediction['explanation'],
                    'profile_used': metadata['profile_used'],
                    'optimal_refinement_step': metadata['optimal_refinement_step'],
                    'refinement_info': metadata['refinement_info'],
                    'error': abs(prediction['rating'] - metadata['ground_truth']) if metadata['ground_truth'] is not None else None
                }
                test_predictions.append(test_prediction)
            except Exception as e:
                print(f"Error processing test prediction {i}: {e}")
                continue
        
        return test_predictions
    
    def save_test_predictions(self, test_predictions, output_dir):
        if not test_predictions:
            print("No test predictions to save.")
            return
        
        # Create detailed format with refinement information
        detailed_predictions = []
        for pred in test_predictions:
            detailed_pred = {
                "user_id": pred['user_id'],
                "predicted_rating": pred['predicted_rating'],
                "ground_truth": pred['ground_truth'],
                "explanation": pred['explanation'],
                "optimal_refinement_step": pred['optimal_refinement_step'],
                "refinement_info": pred['refinement_info'],
                "error": pred['error']
            }
            detailed_predictions.append(detailed_pred)
        
        # Save detailed predictions
        predictions_path = os.path.join(output_dir, "test_predictions.json")
        with open(predictions_path, 'w', encoding='utf-8') as f:
            json.dump(detailed_predictions, f, indent=2, ensure_ascii=False)
        
        print(f"Test predictions saved to: {predictions_path}")
        
        # Create and save test summary with refinement analysis
        predictions_with_gt = [p for p in test_predictions if p['ground_truth'] is not None]
        if predictions_with_gt:
            test_errors = [p['error'] for p in predictions_with_gt]
            optimal_steps = [p['optimal_refinement_step'] for p in predictions_with_gt]
            
            # Refinement step distribution
            step_distribution = {}
            for step in optimal_steps:
                step_key = f"step_{step}"
                step_distribution[step_key] = step_distribution.get(step_key, 0) + 1
            
            # Performance by refinement step
            performance_by_step = {}
            for step in set(optimal_steps):
                step_predictions = [p for p in predictions_with_gt if p['optimal_refinement_step'] == step]
                step_errors = [p['error'] for p in step_predictions]
                
                performance_by_step[f"step_{step}"] = {
                    "count": len(step_predictions),
                    "mean_error": float(np.mean(step_errors)),
                    "median_error": float(np.median(step_errors)),
                    "min_error": float(np.min(step_errors)),
                    "max_error": float(np.max(step_errors))
                }
            
            test_summary = {
                "test_overview": {
                    "total_predictions": len(test_predictions),
                    "predictions_with_ground_truth": len(predictions_with_gt),
                    "mean_absolute_error": float(np.mean(test_errors)),
                    "median_absolute_error": float(np.median(test_errors)),
                    "rmse": float(np.sqrt(np.mean(np.array(test_errors)**2))),
                    "min_error": float(np.min(test_errors)),
                    "max_error": float(np.max(test_errors))
                },
                "refinement_analysis": {
                    "optimal_step_distribution": step_distribution,
                    "mean_optimal_step": float(np.mean(optimal_steps)),
                    "median_optimal_step": float(np.median(optimal_steps)),
                    "users_optimal_at_initial": len([s for s in optimal_steps if s == 0]),
                    "users_optimal_after_refinement": len([s for s in optimal_steps if s > 0]),
                    "performance_by_optimal_step": performance_by_step
                },
                "refinement_effectiveness": {
                    "initial_optimal_percentage": (len([s for s in optimal_steps if s == 0]) / len(optimal_steps)) * 100,
                    "refinement_beneficial_percentage": (len([s for s in optimal_steps if s > 0]) / len(optimal_steps)) * 100,
                    "most_common_optimal_step": max(step_distribution, key=step_distribution.get).replace('step_', ''),
                    "refinement_step_range": {
                        "min_step": int(np.min(optimal_steps)),
                        "max_step": int(np.max(optimal_steps))
                    }
                }
            }
            
            # Save test summary
            summary_path = os.path.join(output_dir, "test_summary.json")
            with open(summary_path, 'w', encoding='utf-8') as f:
                json.dump(test_summary, f, indent=2, ensure_ascii=False)
            
            print(f"Test summary saved to: {summary_path}")
            print(f"Test predictions: {len(test_predictions)} total, {len(predictions_with_gt)} with ground truth")
            print(f"Mean Absolute Error: {np.mean(test_errors):.4f}")
            print(f"RMSE: {np.sqrt(np.mean(np.array(test_errors)**2)):.4f}")
            print(f"Mean optimal refinement step: {np.mean(optimal_steps):.2f}")
            print(f"Users optimal at initial step: {len([s for s in optimal_steps if s == 0])}")
            print(f"Users optimal after refinement: {len([s for s in optimal_steps if s > 0])}")
        else:
            print(f"Test predictions: {len(test_predictions)} total (no ground truth available)")
    
    def run_full_pipeline(self, data, test_df, save_results=True):
        print("=== PHASE 1: PROFILE GENERATION AND REFINEMENT ===")
        user_results = self.process_batch(data, save_results=save_results)
        
        print("\n=== PHASE 2: TEST REVIEW PREDICTION ===")
        test_predictions = self.predict_test_reviews(user_results, test_df)
                
        output_dir = self.create_output_directory()
        self.save_test_predictions(test_predictions, output_dir)
        

def main():
    parser = argparse.ArgumentParser(description="TPB Profile System for rating prediction and refinement")
    
    parser.add_argument(
        "--model_name", 
        type=str, 
        default="meta-llama/Llama-3.2-3B-Instruct",
        help="Name of the LLM model to use (default: meta-llama/Llama-3.2-3B-Instruct)"
    )
    
    parser.add_argument(
        "--max_refinements", 
        type=int, 
        default=10,
        help="Number of refinement iterations (default: 10)"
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
        default=32,
        help="Batch size for processing multiple users at once (default: 32)"
    )
    
    parser.add_argument(
        "--max_retries", 
        type=int, 
        default=3,
        help="Maximum number of retries for failed operations (default: 3)"
    )
    
    args = parser.parse_args()
    
    # Initialize system with provided model name
    system = TPBProfileSystem(
        model_name=args.model_name,
        tensor_parallel_size=args.tensor_parallel_size,
        max_refinements=args.max_refinements,
        error_threshold=0.5,  # Not used anymore but keep for compatibility
        force_all_refinements=True,  # Not used anymore but keep for compatibility
        batch_size=args.batch_size,
        max_retries=args.max_retries
    )

    # Load data
    data, answer, test_df = system.load_data()
    
    # Run pipeline with provided arguments
    system.run_full_pipeline(
        data=data, 
        test_df=test_df,
        save_results=True
    )


if __name__ == "__main__":
    main()