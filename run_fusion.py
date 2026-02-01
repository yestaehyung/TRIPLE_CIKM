import argparse
import json
import logging
import os
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import List, Dict, Any, Optional
from datetime import datetime, timezone, timedelta
from enum import Enum

import pandas as pd
from tqdm import tqdm
from vllm import LLM, SamplingParams
from vllm.sampling_params import GuidedDecodingParams
from pydantic import BaseModel, Field, create_model
import ast
import re

class RatingResponse(BaseModel):
    explanation: str
    rating: float


# Profile Response classes based on number of elements (1-4)
class ProfileResponse1(BaseModel):  # 1 element: attitude only +  subjective_norm
    attitude: str
    subjective_norm: str

class ProfileResponse2(BaseModel):  # 2 elements: attitude + perceived_behavioral_control
    attitude: str
    perceived_behavioral_control: str

class ProfileResponse3(BaseModel):  # 3 elements: subjective_norm + perceived_behavioral_control
    subjective_norm: str
    perceived_behavioral_control: str


class ProfileResponse4(BaseModel):  # 4 elements: all TPB elements
    attitude: str
    subjective_norm: str
    perceived_behavioral_control: str

# Mapping from number of elements to corresponding classes
PROFILE_RESPONSE_MAPPING = {
    1: ProfileResponse1,
    2: ProfileResponse2,
    3: ProfileResponse3,
    4: ProfileResponse4,
}

def get_profile_response_class(elements: int) -> type[BaseModel]:
    """Get the appropriate ProfileResponse class based on number of elements."""
    if elements in PROFILE_RESPONSE_MAPPING:
        return PROFILE_RESPONSE_MAPPING[elements]
    else:
        # Default to 3 elements if invalid number
        return ProfileResponse3

# Default configuration
DEFAULT_ELEMENTS = 4
ProfileResponse = ProfileResponse3  # Default to 3-element version

@dataclass
class Config:
    
    model_name: str = "google/gemma-3-27b-it"
    dev_json: str = "./datasets/time_based_dev_questions.json"
    test_csv: str = "./datasets/testset.csv"
    profile_prompt_file: Optional[str] = None
    rating_prompt_file: Optional[str] = None
    profiles_out: Optional[str] = None
    ratings_out: Optional[str] = None
    existing_profiles_file: Optional[str] = None  # Use existing profiles instead of generating new ones
    
    # Profile configuration - number of elements to use (1-4)
    elements: int = DEFAULT_ELEMENTS
    
    # LLM parameters
    tensor_parallel_size: int = 2
    temperature: float = 0.0
    top_p: float = 0.95
    max_tokens: int = 1000
    batch_size: int = 32  # Batch processing size
    
    # Environment
    hf_cache_dir: str = "/data/hf_cache"
    hf_token: str = "YOUR_HF_TOKEN_HERE"
    
    def get_profile_response_class(self) -> type[BaseModel]:
        """Get the appropriate ProfileResponse class for current configuration."""
        return get_profile_response_class(self.elements)
    
    def setup_environment(self) -> None:
        """Setup environment variables."""
        os.environ["HF_HOME"] = self.hf_cache_dir
        os.environ["HF_TOKEN"] = self.hf_token


class FileUtils:
    
    @staticmethod
    def load_json(path: str | Path) -> Any:
        """Load JSON file with error handling."""
        try:
            with open(path, "r", encoding="utf-8") as fp:
                return json.load(fp)
        except FileNotFoundError:
            logging.error(f"File not found: {path}")
            raise
        except json.JSONDecodeError as e:
            logging.error(f"Invalid JSON in {path}: {e}")
            raise

    @staticmethod
    def save_json(obj: Any, path: str | Path) -> None:
        """Save object as JSON with error handling."""
        try:
            path = Path(path)
            path.parent.mkdir(parents=True, exist_ok=True)
            with open(path, "w", encoding="utf-8") as fp:
                json.dump(obj, fp, indent=4, ensure_ascii=False)
            logging.info(f"Saved JSON to: {path}")
        except Exception as e:
            logging.error(f"Failed to save JSON to {path}: {e}")
            raise

    @staticmethod
    def load_text(path: str | Path) -> str:
        """Load text file with error handling."""
        try:
            return Path(path).read_text(encoding="utf-8")
        except FileNotFoundError:
            logging.error(f"Text file not found: {path}")
            raise
        except Exception as e:
            logging.error(f"Failed to read text file {path}: {e}")
            raise


class PathGenerator:
    
    @staticmethod
    def generate_output_paths(
        profile_prompt_file: str,
        rating_prompt_file: str,
        model_name: str,
        profiles_out: Optional[str] = None,
        ratings_out: Optional[str] = None
    ) -> tuple[Path, Path]:
        """Generate output paths based on prompt files and current date."""
        
        if profiles_out and ratings_out:
            return Path(profiles_out), Path(ratings_out)
        
        profile_stem = Path(profile_prompt_file).stem
        rating_stem = Path(rating_prompt_file).stem
        
        # Extract model name for filename (remove special characters and path separators)
        model_filename = model_name.replace("/", "_").replace("-", "_").replace(":", "_")
        
        KST = timezone(timedelta(hours=9))
        run_date = datetime.now(KST).strftime("%Y%m%d")
        
        profiles_path = (
            Path("./result/profile") / f"{model_filename}_{profile_stem}_{run_date}.json"
        )
        ratings_path = (
            Path("./result/rating") / f"{model_filename}_{profile_stem}_{rating_stem}_{run_date}.json"
        )
        
        return profiles_path, ratings_path
    
    @staticmethod
    def generate_rating_path_from_profile_file(
        existing_profiles_file: str,
        rating_prompt_file: str,
        model_name: str,
        ratings_out: Optional[str] = None
    ) -> Path:
        """Generate rating output path based on existing profile file name."""
        
        if ratings_out:
            return Path(ratings_out)
        
        # Extract profile prompt name from existing profile file
        profile_file = Path(existing_profiles_file)
        profile_filename = profile_file.stem
        
        # Extract model name part from existing filename to avoid duplication
        # The existing file should already contain model name
        if "_" in profile_filename:
            parts = profile_filename.split("_")
            if len(parts) >= 3:
                # Keep the model name part and profile prompt name (all except the last date part)
                existing_prefix = "_".join(parts[:-1])  # Everything except the date
            else:
                # Fallback: use the entire filename without extension
                existing_prefix = profile_filename
        else:
            # Fallback: use the entire filename
            existing_prefix = profile_filename
        
        rating_stem = Path(rating_prompt_file).stem
        KST = timezone(timedelta(hours=9))
        run_date = datetime.now(KST).strftime("%Y%m%d")
        
        # Create rating path using existing prefix (which already contains model name)
        ratings_path = (
            Path("./result/rating") / 
            f"{existing_prefix}_{rating_stem}_{run_date}.json"
        )
        
        return ratings_path


class LLMManager:
    
    def __init__(self, config: Config):
        self.config = config
        self.llm: Optional[LLM] = None
        self.sampler: Optional[SamplingParams] = None
        self.structured_sampler_rating: Optional[SamplingParams] = None
        self.structured_sampler_profile: Optional[SamplingParams] = None
        
    def initialize(self) -> None:
        """Initialize LLM and sampling parameters with guided decoding support."""
        try:
            logging.info(f"Initializing LLM: {self.config.model_name}")
            self.llm = LLM(
                model=self.config.model_name,
                tensor_parallel_size=self.config.tensor_parallel_size,
                task="generate",
                dtype='bfloat16'
            )
            
            # Standard sampler
            self.sampler = SamplingParams(
                temperature=self.config.temperature,
                top_p=self.config.top_p,
                max_tokens=self.config.max_tokens
            )
            
            # Structured sampler for ratings
            rating_schema = RatingResponse.model_json_schema()
            guided_decoding_rating = GuidedDecodingParams(json=rating_schema)
            self.structured_sampler_rating = SamplingParams(
                guided_decoding=guided_decoding_rating,
                temperature=self.config.temperature,
                top_p=self.config.top_p,
                max_tokens=self.config.max_tokens
            )
            
            # Structured sampler for profiles  
            profile_schema = self.config.get_profile_response_class().model_json_schema()
            guided_decoding_profile = GuidedDecodingParams(json=profile_schema)
            self.structured_sampler_profile = SamplingParams(
                guided_decoding=guided_decoding_profile,
                temperature=self.config.temperature,
                top_p=self.config.top_p,
                max_tokens=self.config.max_tokens
            )
            
            logging.info("LLM initialized successfully with guided decoding support")
            
        except Exception as e:
            logging.error(f"Failed to initialize LLM: {e}")
            raise
    
    def generate(self, prompt: str, structured: bool = False, output_type: str = "rating") -> str:
        """Generate text using the LLM with optional structured output."""
        if not self.llm or not self.sampler:
            raise RuntimeError("LLM not initialized. Call initialize() first.")
        
        try:
            if structured:
                sampler = (self.structured_sampler_rating if output_type == "rating" 
                          else self.structured_sampler_profile)
            else:
                sampler = self.sampler
                
            outputs = self.llm.chat(
                [[{"role": "user", "content": prompt}]], 
                sampler, 
                use_tqdm=False
            )
            return outputs[0].outputs[0].text
        except Exception as e:
            logging.error(f"LLM generation failed: {e}")
            raise
    
    def generate_batch(self, prompts: List[str], structured: bool = False, output_type: str = "rating") -> List[str]:
        """Generate text for multiple prompts in a batch with optional structured output."""
        if not self.llm or not self.sampler:
            raise RuntimeError("LLM not initialized. Call initialize() first.")
        
        try:
            if structured:
                sampler = (self.structured_sampler_rating if output_type == "rating" 
                          else self.structured_sampler_profile)
            else:
                sampler = self.sampler
                
            batch_prompts = [[{"role": "user", "content": prompt}] for prompt in prompts]
            outputs = self.llm.chat(batch_prompts, sampler, use_tqdm=False)
            return [output.outputs[0].text for output in outputs]
        except Exception as e:
            logging.error(f"LLM batch generation failed: {e}")
            raise


class ProfileGenerator:
    """Handles profile generation from user history."""
    
    def __init__(self, llm_manager: LLMManager, config: Config):
        self.llm_manager = llm_manager
        self.config = config
    
    def generate_profiles(
        self,
        dev_json_path: str | Path,
        prompt_template: str,
        batch_size: int = 16,
    ) -> List[Dict[str, Any]]:
        """Generate user profiles from development data using batch processing with structured output."""
        
        logging.info(f"Loading development data from: {dev_json_path}")
        data = FileUtils.load_json(dev_json_path)
        results: List[Dict[str, Any]] = []

        logging.info("Using structured JSON output for profile generation")
        logging.info(f"Generating profiles for {len(data)} users with batch size {batch_size}")
        
        batch_prompts = []
        batch_ids = []
        
        for idx, row in tqdm(enumerate(data), total=len(data), desc="Preparing Profile Batches"):
            try:
                review_history = row["profile"][-1]["text"]
                prompt = prompt_template.format(history=review_history)
                
                batch_prompts.append(prompt)
                batch_ids.append(int(row["id"]))
                
                # Process batch when full or at the end
                if len(batch_prompts) == batch_size or idx == len(data) - 1:
                    try:
                        outputs = self.llm_manager.generate_batch(
                            batch_prompts, 
                            structured=True, 
                            output_type="profile"
                        )
                        
                        for i, output in enumerate(outputs):
                            results.append({
                                "id": batch_ids[i],
                                "output": output
                            })
                            
                            # Log sample output for debugging (first result only)
                            if len(results) == 1:
                                logging.debug(f"Sample profile output: {output[:100]}...")
                        
                        logging.debug(f"Processed batch of {len(batch_prompts)} profiles")
                        
                    except Exception as e:
                        logging.error(f"Batch processing failed for profiles {batch_ids}: {e}")
                        # Fallback to individual processing for this batch
                        for j, prompt in enumerate(batch_prompts):
                            try:
                                output = self.llm_manager.generate(
                                    prompt, 
                                    structured=True, 
                                    output_type="profile"
                                )
                                results.append({
                                    "id": batch_ids[j],
                                    "output": output
                                })
                            except Exception as individual_e:
                                logging.error(f"Failed to generate profile for user {batch_ids[j]}: {individual_e}")
                                continue
                    
                    # Reset batch
                    batch_prompts = []
                    batch_ids = []
                    
            except Exception as e:
                logging.error(f"Failed to prepare profile for user {row.get('id', 'unknown')}: {e}")
                continue

        logging.info(f"Generated {len(results)} profiles successfully")
        return results

class RatingPredictor:
    """Handles rating predictions based on profiles and reviews."""
    
    def __init__(self, llm_manager: LLMManager, config: Config):
        self.llm_manager = llm_manager
        self.config = config
    
    def predict_ratings(
        self,
        test_csv_path: str | Path,
        profiles: List[Dict[str, Any]],
        prompt_template: str,
        batch_size: int = 16,
    ) -> List[Dict[str, Any]]:
        """Predict ratings based on profiles and test reviews using batch processing with structured output."""
        
        logging.info(f"Loading test data from: {test_csv_path}")
        test_df = pd.read_csv(test_csv_path)
        results: List[Dict[str, Any]] = []

        logging.info("Using structured JSON output for rating prediction")

        if len(profiles) != len(test_df):
            logging.warning(
                f"Mismatch between profiles ({len(profiles)}) and test data ({len(test_df)})"
            )

        logging.info(f"Predicting ratings for {len(test_df)} reviews with batch size {batch_size}")
        
        batch_prompts = []
        batch_ids = []
        
        for idx, row in tqdm(test_df.iterrows(), total=len(test_df), desc="Preparing Rating Batches"):
            try:
                if idx >= len(profiles):
                    logging.error(f"No profile available for test row {idx}")
                    continue
                try:
                    profile = ast.literal_eval(profiles[idx]["output"])
                except:                    
                    profile = profiles[idx]["output"]

                prompt = prompt_template.format(
                    profile=profile,
                    review=row.review,
                )
                
                batch_prompts.append(prompt)
                batch_ids.append(int(row.id))
                
                # Process batch when full or at the end
                if len(batch_prompts) == batch_size or idx == len(test_df) - 1:
                    try:
                        outputs = self.llm_manager.generate_batch(
                            batch_prompts, 
                            structured=True, 
                            output_type="rating"
                        )
                        
                        for i, output in enumerate(outputs):
                            results.append({
                                "id": batch_ids[i],
                                "output": output
                            })
                        
                        logging.debug(f"Processed batch of {len(batch_prompts)} ratings")
                        
                    except Exception as e:
                        logging.error(f"Batch processing failed for ratings {batch_ids}: {e}")
                        # Fallback to individual processing for this batch
                        for j, prompt in enumerate(batch_prompts):
                            try:
                                output = self.llm_manager.generate(
                                    prompt, 
                                    structured=True, 
                                    output_type="rating"
                                )
                                results.append({
                                    "id": batch_ids[j],
                                    "output": output
                                })
                            except Exception as individual_e:
                                logging.error(f"Failed to predict rating for review {batch_ids[j]}: {individual_e}")
                                continue
                    
                    # Reset batch
                    batch_prompts = []
                    batch_ids = []
                
            except Exception as e:
                logging.error(f"Failed to prepare rating for review {row.get('id', 'unknown')}: {e}")
                continue

        logging.info(f"Predicted {len(results)} ratings successfully")
        return results

class ProfileRatingPipeline:
    
    def __init__(self, config: Config):
        self.config = config
        self.llm_manager = LLMManager(config)
        self.profile_generator = ProfileGenerator(self.llm_manager, config)
        self.rating_predictor = RatingPredictor(self.llm_manager, config)
    
    def run(self) -> None:
        """Run the complete pipeline."""
        
        # Setup
        self.config.setup_environment()
        
        # Load prompts
        logging.info("Loading prompt templates")
        rating_prompt = FileUtils.load_text(self.config.rating_prompt_file)
        
        # Generate output paths and display them at the start
        if self.config.existing_profiles_file:
            logging.info(f"Using existing profiles from: {self.config.existing_profiles_file}")
            
            # Generate rating output path based on existing profile file
            ratings_path = PathGenerator.generate_rating_path_from_profile_file(
                self.config.existing_profiles_file,
                self.config.rating_prompt_file,
                self.config.model_name,
                self.config.ratings_out
            )
            
            logging.info(f"📁 Output files will be saved to:")
            logging.info(f"   • Ratings: {ratings_path}")
            
        else:
            # Generate new profiles
            profile_prompt = FileUtils.load_text(self.config.profile_prompt_file)
            
            # Generate output paths
            profiles_path, ratings_path = PathGenerator.generate_output_paths(
                self.config.profile_prompt_file,
                self.config.rating_prompt_file,
                self.config.model_name,
                self.config.profiles_out,
                self.config.ratings_out
            )
            
            logging.info(f"📁 Output files will be saved to:")
            logging.info(f"   • Profiles: {profiles_path}")
            logging.info(f"   • Ratings: {ratings_path}")
        
        # Initialize LLM after displaying output paths
        self.llm_manager.initialize()
        
        # Execute pipeline steps
        if self.config.existing_profiles_file:
            profiles = FileUtils.load_json(self.config.existing_profiles_file)
            logging.info(f"Skipping profile generation - using existing profiles")
        else:
            # Generate profiles
            logging.info("Starting profile generation")
            profiles = self.profile_generator.generate_profiles(
                self.config.dev_json, 
                profile_prompt,
                self.config.batch_size
            )
            FileUtils.save_json(profiles, profiles_path)
        
        # Predict ratings
        logging.info("Starting rating prediction")
        ratings = self.rating_predictor.predict_ratings(
            self.config.test_csv, 
            profiles, 
            rating_prompt,
            self.config.batch_size
        )
        FileUtils.save_json(ratings, ratings_path)
        
        logging.info(f"🎉 Pipeline completed successfully!")
        if not self.config.existing_profiles_file:
            logging.info(f"✅ Profiles saved to: {profiles_path}")
        logging.info(f"✅ Ratings saved to: {ratings_path}")


def setup_logging(level: str = "INFO") -> None:
    """Setup logging configuration."""
    logging.basicConfig(
        level=getattr(logging, level.upper()),
        format='%(asctime)s - %(levelname)s - %(message)s',
        handlers=[
            logging.StreamHandler(),
            logging.FileHandler('profile_gen.log')
        ]
    )


def parse_arguments() -> argparse.Namespace:
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(
        description="Generate TPB profiles and star-rating predictions with Gemma-3-27B-IT",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter
    )

    parser.add_argument(
        "--model_name", 
        default="google/gemma-3-27b-it",
        help="Name of the LLM model to use"
    )
    parser.add_argument(
        "--dev_json", 
        default="./datasets/time_based_dev_questions.json",
        help="Path to development JSON file"
    )
    parser.add_argument(
        "--test_csv", 
        default="./datasets/testset.csv",
        help="Path to test CSV file"
    )
    parser.add_argument(
        "--profile_prompt_file",
        required=False,
        help="Path to profile generation prompt template (required if --existing_profiles_file not provided)"
    )
    parser.add_argument(
        "--rating_prompt_file",
        required=True,
        help="Path to rating prediction prompt template"
    )
    parser.add_argument(
        "--profiles_out", 
        default=None,
        help="Output path for profiles (auto-generated if not specified)"
    )
    parser.add_argument(
        "--ratings_out", 
        default=None,
        help="Output path for ratings (auto-generated if not specified)"
    )
    parser.add_argument(
        "--existing_profiles_file",
        default=None,
        help="Path to existing profiles file (skip profile generation and use this file instead)"
    )
    parser.add_argument(
        "--log_level",
        default="INFO",
        choices=["DEBUG", "INFO", "WARNING", "ERROR"],
        help="Logging level"
    )
    parser.add_argument(
        "--batch_size",
        type=int,
        default=64,
        help="Batch size for LLM processing"
    )
    parser.add_argument(
        "--elements",
        type=int,
        default=DEFAULT_ELEMENTS,
        choices=[1, 2, 3, 4],
        help="Number of profile elements to use (1=attitude+subjective_norm, 2=attitude+perceived_behavioral_control, 3=subjective_norm+perceived_behavioral_control 4=all TPB elements). Default is 3."
    )
    
    args = parser.parse_args()
    
    # Validate arguments
    if not args.existing_profiles_file and not args.profile_prompt_file:
        parser.error("Either --profile_prompt_file or --existing_profiles_file must be provided")
    
    if args.existing_profiles_file and not Path(args.existing_profiles_file).exists():
        parser.error(f"Existing profiles file not found: {args.existing_profiles_file}")

    return args


def main() -> None:
    """Main entry point."""
    args = parse_arguments()
    setup_logging(args.log_level)
    
    logging.info("Starting Profile and Rating Prediction Pipeline")
    
    # Log profile configuration
    element_descriptions = {
        1: "attitude + subjective_norm", 
        2: "attitude + perceived_behavioral_control",
        3: "subjective_norm + perceived_behavioral_control",
        4: "attitude + subjective_norm + perceived_behavioral_control"
    }
    logging.info(f"Using {args.elements} profile elements: {element_descriptions[args.elements]}")
    
    try:
        config = Config(
            model_name=args.model_name,
            dev_json=args.dev_json,
            test_csv=args.test_csv,
            profile_prompt_file=args.profile_prompt_file,
            rating_prompt_file=args.rating_prompt_file,
            profiles_out=args.profiles_out,
            ratings_out=args.ratings_out,
            existing_profiles_file=args.existing_profiles_file,
            batch_size=args.batch_size,
            elements=args.elements,
        )
        
        # Log which ProfileResponse class will be used
        profile_class = config.get_profile_response_class()
        logging.info(f"Using ProfileResponse class: {profile_class.__name__}")
        
        pipeline = ProfileRatingPipeline(config)
        pipeline.run()
        
    except Exception as e:
        logging.error(f"Pipeline failed: {e}")
        raise


if __name__ == "__main__":
    main() 
    sys.exit(0) 