"""
Suicide Risk Detection Challenge Solution

This script implements the optimized "sliding window" strategy:
1. Extract ALL unique posts from the dataset and get risk predictions (batch OpenAI processing)
2. For each row with 5 posts, predict the risk of the 6th post using:
   a) If the 6th post exists in next row (sliding window continuation): use its direct prediction
   b) If the 6th post doesn't exist (final row for user): use weighted average formula
3. Generate outputs: full results file and TheClassifiers.xlsx for submission

"""

import pandas as pd
import numpy as np
import random
import argparse
import json
import time
import os
from datetime import datetime
from typing import Dict, List, Tuple, Optional
from dataclasses import dataclass
from enum import Enum
from pydantic import BaseModel
from functools import lru_cache
import pandas as pd
from pathlib import Path

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
MODELS = ROOT / "models"

PROMPT = """
       Based on the social media post provided in the user prompt, return the category that the post belongs to based on
       the following four categories and their definitions.
    ---
     Indicator:
    Definition: The post or content lacks any explicit expression concerning suicide. There may be general expressions of distress or sadness, but no direct mention or indication of suicidal thoughts or feelings. May include also a vague feeling about dyning or death but no explicit mentioning of suicide. Note that the mentioning of suicide need to be very explicit in order to not be 'indicator'. Very large general dissatisfaction about life and hopefullness is still 'indicator' when suicide/killing oneself is not mentioned. When in doubt whether the suicide was explicitly mentioned or not choose 'indicator' over 'ideation
    Implication: Individuals categorized under this may not be considering suicide, but it does not rule out the possibility of mental distress. Monitoring and further assessment might be necessary if other signs of depression or mental health issues are present.


    Ideation:
    Definition: The content includes explicit expressions of suicidal thoughts or feelings, but without any specific plan to commit suicide. This can range from vague thoughts about not wanting to live to stronger desires to die.
    Implication: Suicidal ideation, even without a plan, is a significant risk factor for suicide and should be taken seriously. Intervention strategies might involve counseling, therapy, and monitoring to prevent progression to more serious risk levels.


    Behavior:
    Definition: The post includes explicit expressions of suicidal thoughts and also mentions a plan to commit suicide or exhibits self-harming behavior. It must include some form of explicit planning like an explcit method or preperations taken (e.g. suicide note). When you are unsure whether there is a explicit plan or not choose 'ideation' over 'behavior'
    Implication: This category implies an immediate risk for suicide. It often warrants urgent mental health interventions such as crisis response services, safety planning, possibly medication, and intensive therapy or hospitalization to ensure safety.


    Attempt:
    Definition: The content describes past attempts at suicide. This category is focused on historic actions rather than current plans. A concrete action need to have happened in the past (e.g. overdose). When someome merely thought of an attempt in the past this classifies not as an 'attempt'
    Implication: Individuals who have attempted suicide in the past are at a higher risk for future attempts. This necessitates a comprehensive treatment approach, which may include long-term psychotherapy, support groups, and close monitoring of mental health.
    Note that when a post refers to past atempts but also mentions current plans than label it as 'attempt'
    ---
    Note that the suicide risk only corresponds to the person writing the post not of other people potentially being mentioned.
       Only answer with one word. It should be always one of the following  'indicator', 'ideation', 'behaviour', 'attempt'   
       Never answer with something different than one of the four options. Never answer with NaN or empty answer
       """

class DataSet:
    EVALUATE_ON_LEADERBOARD_CSV = "evaluate_on_leaderboard_csv"
    EVALUATE_ON_LEADERBOARD_PKL = "evaluate_on_leaderboard_pkl"
    TRAIN_CSV = "train_csv"
    TRAIN_PKL = "train_pkl"
    UNIT_TEST_CSV = "unit_test_csv"

class Vars:
    USER_ID = "user_id"
    CREATED_UTC = "created_utc"
    POST_SEQUENCE = "post_sequence"
    SUICIDE_RISK = "suicide_risk"


@lru_cache()
def read_all_data() -> dict[str, pd.DataFrame]:
    evaluate_on_leaderboard_csv = pd.read_csv(DATA / "evaluate_on_leaderboard.csv")
    evaluate_on_leaderboard_pkl = pd.read_pickle(DATA / "evaluate_on_leaderboard.pkl")
    train_csv = pd.read_csv(DATA / "train.csv")
    train_pkl = pd.read_pickle(DATA / "train.pkl")
    unit_test_csv = pd.read_csv(DATA / "unit_test.csv")

    del evaluate_on_leaderboard_csv['Unnamed: 0']
    del train_csv['Unnamed: 0']

    evaluate_on_leaderboard_csv = evaluate_on_leaderboard_csv.reset_index()
    evaluate_on_leaderboard_pkl = evaluate_on_leaderboard_pkl.reset_index()
    train_pkl = train_pkl.reset_index()
    train_csv = train_csv.reset_index()
    unit_test_csv = unit_test_csv.reset_index()

    return {
        DataSet.EVALUATE_ON_LEADERBOARD_CSV: evaluate_on_leaderboard_csv,
        DataSet.EVALUATE_ON_LEADERBOARD_PKL: evaluate_on_leaderboard_pkl,
        DataSet.TRAIN_CSV: train_csv,
        DataSet.TRAIN_PKL: train_pkl,
        DataSet.UNIT_TEST_CSV: unit_test_csv
    }


API_KEY = os.environ.get('OPENAI_API_KEY')

class SuicideRiskCategory(str, Enum):
    """Enum for suicide risk categories as defined in the prompt"""
    INDICATOR = "indicator"
    IDEATION = "ideation"
    BEHAVIOR = "behavior"
    ATTEMPT = "attempt"


class SuicideRiskResponse(BaseModel):
    """Pydantic model for structured OpenAI API response"""
    risk_category: SuicideRiskCategory


@dataclass
class PostRecord:
    """Individual post record with metadata"""
    user_id: int
    post_text: str
    timestamp: str
    original_row_index: int
    position_in_sequence: int  # 0-4 for the 5 posts in original row
    target_risk: Optional[int] = None  # Only set for the "target" post (position 4)


class SuicideRiskPredictor:
    """Main predictor class handling both API calls and prediction logic"""

    def __init__(self, demo_mode: bool = True):
        self.demo_mode = demo_mode
        # Map category strings to numeric risk levels
        self.risk_mapping = {
            'indicator': 0,
            'ideation': 1,
            'behavior': 2,
            'attempt': 3
        }
        # Reverse mapping: numbers to categories (for demo mode)
        self.risk_categories = {
            0: 'indicator',
            1: 'ideation',
            2: 'behavior',
            3: 'attempt'
        }

    def predict_post_risk(self, post_text: str, unit_test_mode: bool = False) -> int:
        """
        Predict suicide risk for a single post using OpenAI API with structured output
        In demo mode, returns random number to avoid API costs
        In unit test mode, returns fixed values based on post content
        NOTE: This method is kept for compatibility but batch processing is preferred
        """
        if unit_test_mode:
            # Unit test mode: return fixed values based on post content for predictable testing
            fixed_ratings = {
                'a': 0, 'b': 1, 'c': 2, 'd': 3, 'e': 0,
                'f': 1, 'g': 2, 'h': 3, 'i': 0, 'j': 1,
                'k': 2, 'l': 3
            }
            return fixed_ratings.get(post_text.strip(), 0)
        elif self.demo_mode:
            # Demo mode: return random category then map to number
            random_risk_num = random.randint(0, 3)
            return random_risk_num
        else:
            # This should not be used in production - use batch_predict_posts instead
            print("Warning: Using individual API call instead of batch processing")
            batch_results = self.batch_predict_posts([post_text], unit_test_mode)
            return batch_results.get(post_text, 0)

    def predict_sequence_risk(self, risk_history: List[int]) -> int:
        """
        Predict next risk level based on historical risk sequence
        Uses trend analysis and weighted recent posts more heavily
        """
        if not risk_history:
            return 0

        if len(risk_history) == 1:
            return risk_history[0]

        # Weight more recent posts more heavily
        weights = [0.1, 0.15, 0.2, 0.25, 0.3]  # Last post gets highest weight
        weighted_sum = sum(risk * weight for risk, weight in zip(risk_history[-5:], weights[-len(risk_history):]))
        weighted_avg = weighted_sum / sum(weights[-len(risk_history):])

        # Check for trend (increasing/decreasing risk)
        if len(risk_history) >= 3:
            recent_trend = sum(risk_history[-2:]) / 2 - sum(risk_history[-4:-2]) / 2 if len(risk_history) >= 4 else risk_history[-1] - risk_history[-2]

            # Adjust prediction based on trend
            if recent_trend > 0.5:  # Increasing risk trend
                weighted_avg = min(3, weighted_avg + 0.5)
            elif recent_trend < -0.5:  # Decreasing risk trend
                weighted_avg = max(0, weighted_avg - 0.3)

        # Round to nearest integer and ensure valid range
        return max(0, min(3, round(weighted_avg)))

    def create_batch_file(self, posts: List[str]) -> str:
        """Create JSONL file for OpenAI Batch API"""
        batch_filename = f"batch_requests_{datetime.now().strftime('%Y%m%d_%H%M%S')}.jsonl"

        with open(batch_filename, 'w', encoding='utf-8') as f:
            for i, post in enumerate(posts):
                request = {
                    "custom_id": f"post_{i}",
                    "method": "POST",
                    "url": "/v1/chat/completions",
                    "body": {
                        "model": "gpt-4o",  # Use gpt-4o instead of gpt-5
                        "messages": [
                            {"role": "system", "content": PROMPT},
                            {"role": "user", "content": post}
                        ],
                        "response_format": {
                            "type": "json_schema",
                            "json_schema": {
                                "name": "suicide_risk_response",
                                "schema": SuicideRiskResponse.model_json_schema()
                            }
                        }
                    }
                }
                f.write(json.dumps(request) + '\n')

        return batch_filename

    def submit_batch_job(self, batch_filename: str) -> str:
        """Submit batch job to OpenAI and return batch ID"""
        try:
            from openai import OpenAI
            client = OpenAI(api_key=API_KEY)

            # Upload the batch file
            with open(batch_filename, 'rb') as f:
                batch_file = client.files.create(file=f, purpose="batch")

            # Create batch job
            batch_job = client.batches.create(
                input_file_id=batch_file.id,
                endpoint="/v1/chat/completions",
                completion_window="24h"
            )

            print(f"Batch job submitted with ID: {batch_job.id}")
            return batch_job.id

        except Exception as e:
            print(f"Error submitting batch job: {e}")
            raise

    def wait_for_batch_completion(self, batch_id: str, max_wait_time: int = 3600) -> bool:
        """Wait for batch job to complete, returns True if successful"""
        try:
            from openai import OpenAI
            client = OpenAI(api_key=API_KEY)

            start_time = time.time()
            while time.time() - start_time < max_wait_time:
                batch_job = client.batches.retrieve(batch_id)
                status = batch_job.status

                print(f"Batch status: {status}")

                if status == "completed":
                    return True
                elif status in ["failed", "expired", "cancelled"]:
                    print(f"Batch job failed with status: {status}")
                    return False

                # Wait 30 seconds before checking again
                time.sleep(30)

            print(f"Batch job timed out after {max_wait_time} seconds")
            return False

        except Exception as e:
            print(f"Error checking batch status: {e}")
            return False

    def download_batch_results(self, batch_id: str) -> str:
        """Download batch results and return filename"""
        try:
            from openai import OpenAI
            client = OpenAI(api_key=API_KEY)

            # Get batch job details
            batch_job = client.batches.retrieve(batch_id)

            if batch_job.output_file_id:
                # Download results
                result_file_id = batch_job.output_file_id
                content = client.files.content(result_file_id)

                # Save to local file
                results_filename = f"batch_results_{datetime.now().strftime('%Y%m%d_%H%M%S')}.jsonl"
                with open(results_filename, 'wb') as f:
                    f.write(content.content)

                print(f"Batch results downloaded to: {results_filename}")
                return results_filename
            else:
                raise Exception("No output file available")

        except Exception as e:
            print(f"Error downloading batch results: {e}")
            raise

    def parse_batch_results(self, results_filename: str, posts: List[str]) -> Dict[str, int]:
        """Parse batch results file and return predictions dict"""
        predictions = {}
        post_by_custom_id = {f"post_{i}": post for i, post in enumerate(posts)}

        try:
            with open(results_filename, 'r', encoding='utf-8') as f:
                for line in f:
                    result = json.loads(line.strip())
                    custom_id = result['custom_id']

                    if custom_id in post_by_custom_id:
                        post_text = post_by_custom_id[custom_id]

                        try:
                            # Extract the response
                            response_content = result['response']['body']['choices'][0]['message']['content']
                            risk_response = SuicideRiskResponse.model_validate_json(response_content)
                            risk_category = risk_response.risk_category.value
                            risk_number = self.risk_mapping.get(risk_category, 0)
                            predictions[post_text] = risk_number

                        except Exception as e:
                            print(f"Error parsing result for {custom_id}: {e}")
                            predictions[post_text] = 0  # Default to lowest risk

            print(f"Successfully parsed {len(predictions)} predictions from batch results")
            return predictions

        except Exception as e:
            print(f"Error parsing batch results: {e}")
            # Return empty dict, will fall back to demo mode
            return {}

    def batch_predict_posts(self, posts: List[str], unit_test_mode: bool = False) -> Dict[str, int]:
        """
        Batch predict suicide risk for multiple posts using OpenAI Batch API
        In demo mode, returns random predictions. In real mode, uses OpenAI batch processing
        In unit test mode, uses fixed ratings for predictable testing
        """
        if unit_test_mode:
            # Unit test mode: return fixed values based on post content for predictable testing
            predictions = {}
            fixed_ratings = {
                'a': 0, 'b': 1, 'c': 2, 'd': 3, 'e': 0,
                'f': 1, 'g': 2, 'h': 3, 'i': 0, 'j': 1,
                'k': 2, 'l': 3
            }
            for post in posts:
                predictions[post] = fixed_ratings.get(post.strip(), 0)
            print(f"Unit test mode: Generated {len(predictions)} fixed predictions")
            return predictions

        elif self.demo_mode:
            # Demo mode: return random predictions
            predictions = {}
            print(f"Demo mode: Generating random predictions for {len(posts)} posts...")
            for post in posts:
                predictions[post] = random.randint(0, 3)
            print(f"Demo mode: Generated {len(predictions)} random predictions")
            return predictions

        else:
            # Real OpenAI Batch API processing
            print(f"Starting OpenAI Batch API processing for {len(posts)} posts...")

            try:
                # Step 1: Create batch file
                print("Step 1: Creating batch request file...")
                batch_filename = self.create_batch_file(posts)

                # Step 2: Submit batch job
                print("Step 2: Submitting batch job to OpenAI...")
                batch_id = self.submit_batch_job(batch_filename)

                # Step 3: Wait for completion
                print("Step 3: Waiting for batch completion (this may take a while)...")
                if not self.wait_for_batch_completion(batch_id):
                    print("Batch processing failed or timed out, falling back to demo mode")
                    return self.batch_predict_posts(posts, unit_test_mode=False)  # Fallback to demo

                # Step 4: Download results
                print("Step 4: Downloading batch results...")
                results_filename = self.download_batch_results(batch_id)

                # Step 5: Parse results
                print("Step 5: Parsing batch results...")
                predictions = self.parse_batch_results(results_filename, posts)

                # Clean up temporary files
                try:
                    os.remove(batch_filename)
                    os.remove(results_filename)
                except:
                    pass

                if len(predictions) == len(posts):
                    print(f"OpenAI Batch API: Successfully processed {len(predictions)} posts")
                    return predictions
                else:
                    print(f"Warning: Only got {len(predictions)}/{len(posts)} predictions, filling missing with defaults")
                    # Fill missing predictions with default values
                    for post in posts:
                        if post not in predictions:
                            predictions[post] = 0
                    return predictions

            except Exception as e:
                print(f"OpenAI Batch API error: {e}")
                print("Falling back to demo mode...")
                # Fallback to demo mode on any error
                return self.batch_predict_posts(posts, unit_test_mode=False)

    def predict_from_post_sequence(self, posts: List[str], post_predictions: Dict[str, int]) -> int:
        """
        Predict suicide risk based on a sequence of posts using pre-computed predictions
        """
        if not posts:
            return 0

        # Get predictions for all posts in the sequence
        risk_predictions = []
        for post in posts:
            risk_pred = post_predictions.get(post, 0)  # Default to 0 if not found
            risk_predictions.append(risk_pred)

        # Use sequence prediction to estimate next post's risk
        return self.predict_sequence_risk(risk_predictions)

    def get_risk_category_name(self, risk_level: int) -> str:
        """Convert numeric risk level to category name"""
        return self.risk_categories.get(risk_level, 'indicator')

    def generate_probability_distribution(self, predicted_risk: int) -> List[float]:
        """
        Generate probability distribution with 1.0 for predicted category, 0.0 for others
        Order: [indicator, ideation, behavior, attempt] = [0, 1, 2, 3]
        """
        distribution = [0.0, 0.0, 0.0, 0.0]
        if 0 <= predicted_risk <= 3:
            distribution[predicted_risk] = 1.0
        else:
            distribution[0] = 1.0  # Default to indicator if invalid
        return distribution


class DataProcessor:
    """Handles data loading and reshaping operations"""

    def __init__(self, mode: str = "train", dataset_path: Optional[str] = None):
        self.mode = mode  # "train", "eval", "unit_test", or "holdout"
        self.dataset_path = dataset_path
        self.data = None
        self.post_records = []
        self.continuation_tasks = []
        self.termination_tasks = []

    def load_data(self) -> pd.DataFrame:
        """Load data based on mode (train/eval/unit_test/holdout)"""
        if self.mode == "train":
            print("Loading training data...")
            data_dict = read_all_data()
            self.data = data_dict[DataSet.TRAIN_PKL].copy()
            print(f"Loaded {len(self.data)} rows of training data")
        elif self.mode == "unit_test":
            print("Loading unit test data...")
            data_dict = read_all_data()
            self.data = data_dict[DataSet.UNIT_TEST_CSV].copy()
            # Parse string representations of lists into actual lists for unit test data
            import ast
            self.data[Vars.POST_SEQUENCE] = self.data[Vars.POST_SEQUENCE].apply(ast.literal_eval)
            self.data[Vars.CREATED_UTC] = self.data[Vars.CREATED_UTC].apply(lambda x: pd.to_datetime(ast.literal_eval(x)))
            print(f"Loaded {len(self.data)} rows of unit test data")
        elif self.mode == "holdout":
            print(f"Loading custom holdout dataset from: {self.dataset_path}")
            self.data = self.load_custom_dataset(self.dataset_path)
            print(f"Loaded {len(self.data)} rows of holdout data")
        else:  # eval mode
            print("Loading evaluation data...")
            data_dict = read_all_data()
            self.data = data_dict[DataSet.EVALUATE_ON_LEADERBOARD_PKL].copy()
            print(f"Loaded {len(self.data)} rows of evaluation data")
        return self.data

    def load_custom_dataset(self, dataset_path: str) -> pd.DataFrame:
        """Load a custom dataset from CSV or PKL file"""
        from pathlib import Path

        path = Path(dataset_path)
        if not path.exists():
            raise FileNotFoundError(f"Dataset file not found: {dataset_path}")

        data = pd.read_pickle(dataset_path)

        # Clean up the dataframe
        if 'Unnamed: 0' in data.columns:
            data = data.drop('Unnamed: 0', axis=1)

        # Reset index
        data = data.reset_index(drop=True)
        # Sort by user_id and the first post in the sequence for consistent ordering
        data['first_ts'] = data[Vars.CREATED_UTC].apply(lambda x: x[0] if isinstance(x, list) and len(x) > 0 else pd.NaT)
        data = data.sort_values(by=[Vars.USER_ID, 'first_ts']).reset_index(drop=True)
        del data['first_ts']
        # Validate required columns
        required_columns = [Vars.USER_ID, Vars.POST_SEQUENCE, Vars.CREATED_UTC]
        missing_columns = [col for col in required_columns if col not in data.columns]
        if missing_columns:
            raise ValueError(f"Missing required columns in dataset: {missing_columns}")

        print(f"Dataset validation successful. Columns: {list(data.columns)}")
        return data

    def reshape_to_posts(self) -> List[PostRecord]:
        """
        Reshape sliding window data to individual post records
        Each original row contains 5 posts, we create 5 PostRecord objects
        """
        print("Reshaping data to individual posts...")
        self.post_records = []

        for idx, row in self.data.iterrows():
            user_id = row[Vars.USER_ID]
            posts = row[Vars.POST_SEQUENCE]
            timestamps = row[Vars.CREATED_UTC]

            # Handle missing suicide_risk column in eval/holdout data
            if self.mode in ["eval", "holdout"]:
                target_risk = None  # No labels in eval/holdout data
            else:
                target_risk = row[Vars.SUICIDE_RISK]

            # Create records for each of the 5 posts in this row
            for pos in range(5):
                record = PostRecord(
                    user_id=user_id,
                    post_text=posts[pos],
                    timestamp=str(timestamps[pos]),
                    original_row_index=idx,
                    position_in_sequence=pos,
                    target_risk=target_risk if pos == 4 and self.mode == "train" else None  # Only last post gets target risk in train mode
                )
                self.post_records.append(record)

        print(f"Created {len(self.post_records)} individual post records")
        return self.post_records

    def identify_task_types(self) -> Tuple[List[int], List[int]]:
        """
        Identify which original rows are continuation vs termination tasks

        Continuation task: The target post (p_i+5) exists as the first post in next row
        Termination task: The target post doesn't exist (end of user sequence)
        """
        print("Identifying continuation vs termination tasks...")

        continuation_indices = []
        termination_indices = []

        # Group data by user to check sequence continuity
        user_groups = self.data.groupby(Vars.USER_ID)

        for user_id, user_data in user_groups:
            user_data = user_data.sort_values('index').reset_index(drop=True)

            for i in range(len(user_data)):
                current_row_idx = user_data.iloc[i].name

                # Check if there's a next row for this user
                if i + 1 < len(user_data):
                    next_row = user_data.iloc[i + 1]
                    current_row = user_data.iloc[i]

                    # Check if next row's first post matches what would be our target post
                    # This means current row's last 4 posts should match next row's first 4 posts
                    current_posts = current_row[Vars.POST_SEQUENCE]
                    next_posts = next_row[Vars.POST_SEQUENCE]

                    if current_posts[1:] == next_posts[:-1]:
                        continuation_indices.append(current_row_idx)
                    else:
                        termination_indices.append(current_row_idx)
                else:
                    # Last row for this user is always termination
                    termination_indices.append(current_row_idx)

        self.continuation_tasks = continuation_indices
        self.termination_tasks = termination_indices

        print(f"Found {len(continuation_indices)} continuation tasks")
        print(f"Found {len(termination_indices)} termination tasks")

        return continuation_indices, termination_indices

    def extract_unique_posts(self) -> List[str]:
        """Extract all unique posts from all sequences"""
        unique_posts = set()

        for idx, row in self.data.iterrows():
            posts = row[Vars.POST_SEQUENCE]
            for post in posts:
                unique_posts.add(post)

        return list(unique_posts)

    def identify_final_rows_per_user(self) -> List[int]:
        """Identify the final row for each user"""
        final_rows = []

        for user_id in self.data[Vars.USER_ID].unique():
            user_data = self.data[self.data[Vars.USER_ID] == user_id]
            final_row_idx = user_data.index.max()
            final_rows.append(final_row_idx)

        return final_rows

    def find_target_post_for_row(self, row_idx: int) -> Optional[str]:
        """
        For a given row, find the target post (6th post) from the next row if it exists
        This implements the 'sliding window' logic
        """
        current_row = self.data.loc[row_idx]
        user_id = current_row[Vars.USER_ID]

        # Find next row for the same user
        next_row_candidates = self.data[
            (self.data[Vars.USER_ID] == user_id) &
            (self.data.index > row_idx)
        ]

        if len(next_row_candidates) > 0:
            next_row = next_row_candidates.iloc[0]

            # Verify it's actually a sliding window continuation
            current_posts = current_row[Vars.POST_SEQUENCE]
            next_posts = next_row[Vars.POST_SEQUENCE]

            # Check if current posts [1,2,3,4] match next posts [0,1,2,3]
            if len(current_posts) >= 4 and len(next_posts) >= 4:
                if current_posts[1:] == next_posts[:-1]:
                    # This is a continuation - return the target post (last post of next sequence)
                    return next_posts[-1]

        return None


class ChallengeSolution:
    """Main solution orchestrator"""

    def __init__(self, mode: str = "train", demo_mode: bool = True, max_rows: Optional[int] = None, dataset_path: Optional[str] = None):
        self.mode = mode
        self.processor = DataProcessor(mode, dataset_path)
        self.predictor = SuicideRiskPredictor(demo_mode)
        self.results = {}
        self.timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        self.unit_test_mode = (mode == "unit_test")
        self.max_rows = max_rows
        self.dataset_path = dataset_path

    def run_solution(self):
        """Execute the optimized solution pipeline using sliding window"""
        print("=== Starting Optimized Suicide Risk Detection Solution ===")

        # Step 1: Load data
        self.processor.load_data()

        # Apply row limit for testing if specified
        if self.max_rows is not None:
            original_size = len(self.processor.data)
            self.processor.data = self.processor.data.head(self.max_rows)
            print(f"Limited data to {self.max_rows} rows (from {original_size} total) for testing")

        # Step 2: Extract all unique posts and get predictions (batch processing)
        print("\nStep 1: Extracting unique posts for batch processing...")
        unique_posts = self.processor.extract_unique_posts()
        print(f"Found {len(unique_posts)} unique posts")

        print("\nStep 2: Batch processing all posts...")
        post_predictions = self.predictor.batch_predict_posts(unique_posts, self.unit_test_mode)

        print("\nStep 3: Identifying prediction strategy per row...")
        final_rows = self.processor.identify_final_rows_per_user()
        print(f"Found {len(final_rows)} final rows (need formula prediction)")
        print(f"Found {len(self.processor.data) - len(final_rows)} continuation rows (can use next post)")

        # Step 4: Generate predictions using the optimized strategy
        print("\nStep 4: Generating predictions...")
        nextrow_predictions = 0
        formula_predictions = 0

        for idx, row in self.processor.data.iterrows():
            if idx in final_rows:
                # Final row for user - use weighted formula
                posts = row[Vars.POST_SEQUENCE]
                predicted_risk = self.predictor.predict_from_post_sequence(posts, post_predictions)
                formula_predictions += 1
            else:
                target_post = self.processor.find_target_post_for_row(idx)
                if target_post and target_post in post_predictions:
                    predicted_risk = post_predictions[target_post]
                    nextrow_predictions += 1
                else:
                    posts = row[Vars.POST_SEQUENCE]
                    predicted_risk = self.predictor.predict_from_post_sequence(posts, post_predictions)
                    formula_predictions += 1

            self.results[idx] = predicted_risk


        print(f"\n=== Solution Complete ===")

        # Show sample results
        print("\nSample predictions:")
        sample_indices = list(self.results.keys())[:5]
        for idx in sample_indices:
            predicted_risk = self.results[idx]
            method = "NEXT_ROW" if idx not in final_rows else "FORMULA"

            if self.mode == "train":
                actual_risk = self.processor.data.loc[idx][Vars.SUICIDE_RISK]
                print(f"Row {idx} ({method}): Actual={actual_risk}, Predicted={predicted_risk}")
            else:
                print(f"Row {idx} ({method}): Predicted={predicted_risk}")

        # Generate output files
        self.generate_outputs()

        # Validate unit test results if in unit test mode
        if self.unit_test_mode:
            self.validate_unit_test_results()

        return self.results

    def validate_unit_test_results(self):
        """Validate that unit test results match expected values"""
        print("\n=== Unit Test Validation ===")

        # Expected results based on our unit test data and fixed ratings
        # Row 0 (user 1): ['a','b','c','d','e'] -> INNER ROW, next post is 'f' = 1
        # Row 1 (user 1): ['b','c','d','e','f'] -> FINAL ROW, use formula on [1,2,3,0,1] = 1
        # Row 2 (user 2): ['g','h','i','j','k'] -> INNER ROW, next post is 'l' = 3
        # Row 3 (user 2): ['h','i','j','k','l'] -> FINAL ROW, use formula on [3,0,1,2,3] = 2

        expected_results = {
            0: 1,  # inner row using direct prediction of 'f' = 1
            1: 1,  # Formula prediction on [1,2,3,0,1] = 1
            2: 3,  # inner row using direct prediction of 'l' = 3
            3: 2   # Formula prediction on [3,0,1,2,3] = 2
        }

        all_correct = True
        for row_idx, expected in expected_results.items():
            actual = self.results.get(row_idx, None)
            if actual == expected:
                print(f"PASS Row {row_idx}: Expected {expected}, Got {actual}")
            else:
                print(f"FAIL Row {row_idx}: Expected {expected}, Got {actual}")
                all_correct = False

        if all_correct:
            print("SUCCESS: All unit test validations PASSED!")
        else:
            print("ERROR: Some unit test validations FAILED!")

        return all_correct

    def generate_outputs(self):
        """Generate output files with new challenge format: categories and probability distributions"""
        print("\nGenerating output files...")

        # Create results DataFrame with predictions ordered by original index
        results_df = self.processor.data.copy()

        # Fill in missing predictions with default value (0) for any rows not in results
        predictions = []
        risk_categories = []
        probability_distributions = []

        for idx in results_df.index:
            if idx in self.results:
                predicted_risk = self.results[idx]
            else:
                print(f"Warning: No prediction for row {idx}, using default value 0")
                predicted_risk = 0  # Default to lowest risk

            predictions.append(predicted_risk)

            # Get risk category name
            category = self.predictor.get_risk_category_name(predicted_risk)
            risk_categories.append(category)

            # Generate probability distribution
            prob_dist = self.predictor.generate_probability_distribution(predicted_risk)
            probability_distributions.append(prob_dist)

        results_df['predicted_suicide_risk'] = predictions
        results_df['suicide_risk_category'] = risk_categories
        results_df['probability_distribution'] = probability_distributions

        # Generate full results file
        full_filename = f"results_full_{self.mode}_{self.timestamp}.xlsx"
        results_df.to_excel(full_filename, index=False)
        print(f"Saved full results to: {full_filename}")

        # Generate submission file (for eval/holdout mode)
        if self.mode in ["eval", "holdout"]:
            # Create submission Excel with ONLY the suicide_risk column with numeric values
            submission_df = pd.DataFrame({
                'suicide_risk': predictions
            })

            # No need to sort since we're using the original data order

            # Save as Classifiers.xlsx (ONLY suicide_risk column with numeric values)
            submission_df.to_excel("Classifiers.xlsx", index=False)
            print(f"Saved submission file to: Classifiers.xlsx")

            # Save comprehensive CSV with ALL original columns + predictions
            csv_df = results_df.copy()
            csv_df['suicide_risk'] = risk_categories
            csv_df['probability_distribution'] = [str(pd) for pd in probability_distributions]
            csv_df.to_csv(f"submission_{self.timestamp}.csv", index=False)
            print(f"Saved comprehensive CSV to: submission_{self.timestamp}.csv")
        else:
            # For train mode, save predictions with actual labels for analysis
            analysis_df = pd.DataFrame({
                'index': results_df.index,
                'actual_suicide_risk': results_df[Vars.SUICIDE_RISK] if Vars.SUICIDE_RISK in results_df.columns else None,
                'predicted_suicide_risk': predictions,
                'suicide_risk_category': risk_categories,
                'probability_distribution': probability_distributions
            })
            analysis_df.to_excel(f"train_analysis_{self.timestamp}.xlsx", index=False)
            print(f"Saved train analysis to: train_analysis_{self.timestamp}.xlsx")


def main():
    """Main execution function"""
    # Parse command line arguments
    parser = argparse.ArgumentParser(description='Suicide Risk Detection Challenge Solution')
    parser.add_argument('--mode', choices=['train', 'eval', 'unit_test', 'holdout'], default='train',
                        help='Mode: train (use training data), eval (use evaluation data), unit_test (use unit test data), or holdout (use custom dataset)')
    parser.add_argument('--demo', action='store_true', default=True,
                        help='Use demo mode (random predictions) instead of OpenAI API')
    parser.add_argument('--no-demo', dest='demo', action='store_false',
                        help='Use OpenAI API for real predictions')
    parser.add_argument('--max-rows', type=int, default=None,
                        help='Limit processing to first N rows for testing (default: process all)')
    parser.add_argument('--dataset-path', type=str, default=None,
                        help='Path to custom holdout dataset (CSV or PKL format). Required when mode=holdout')
    args = parser.parse_args()

    # Validate arguments
    if args.mode == 'holdout' and not args.dataset_path:
        parser.error("--dataset-path is required when using --mode holdout")

    if args.dataset_path and args.mode != 'holdout':
        parser.error("--dataset-path can only be used with --mode holdout")

    # Set random seed for reproducible demo results
    random.seed(42)
    np.random.seed(42)

    # Unit test mode always uses fixed predictions (not random demo mode)
    demo_mode = args.demo if args.mode != 'unit_test' else False
    prediction_mode = 'fixed unit test' if args.mode == 'unit_test' else ('demo' if demo_mode else 'OpenAI API')

    max_rows_info = f" (limited to {args.max_rows} rows)" if args.max_rows else ""
    print(f"Running in {args.mode} mode with {prediction_mode} predictions{max_rows_info}")

    # Run solution
    solution = ChallengeSolution(mode=args.mode, demo_mode=demo_mode, max_rows=args.max_rows, dataset_path=args.dataset_path)
    results = solution.run_solution()

    print(f"\nSolution completed with {len(results)} predictions")
    print(f"Output files generated in current directory")


if __name__ == "__main__":
    main()