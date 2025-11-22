from openai import OpenAI
from dotenv import load_dotenv
import os
import json
from pathlib import Path
from PIL import Image
import base64
import re
import numpy as np
import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
from tqdm import tqdm
import threading

load_dotenv()

def load_data(dataset_name: str):
    """
    Load dataset from ./data/v1/{dataset_name}

    Args:
        dataset_name: One of ['panda_orb_full_view', 'panda_realsense_full_view', 'panda_sim_full_view']

    Returns:
        dict: {"data": [{"id": int, "image": PIL.Image, "joint_angles": list[float]}, ...]}
    """
    data_dir = Path("./data/v1") / dataset_name

    if not data_dir.exists():
        raise ValueError(f"Dataset directory not found: {data_dir}")

    # Get all JSON files
    json_files = sorted(data_dir.glob("*.json"))

    data_list = []

    for json_file in json_files:
        # Extract ID from filename (e.g., "000001.json" -> 1)
        file_id = int(json_file.stem)

        # Load JSON data
        with open(json_file, 'r') as f:
            json_data = json.load(f)

        # Load corresponding image
        image_file = data_dir / f"{json_file.stem}.rgb.jpg"
        if not image_file.exists():
            print(f"Warning: Image file not found for {json_file.name}")
            continue

        image = Image.open(image_file)

        # Extract joint angles as dict (positions in radians)
        joint_angles = {joint["name"]: joint["position"] for joint in json_data["sim_state"]["joints"]}

        data_list.append({
            "id": file_id,
            "image": image,
            "joint_angles": joint_angles
        })

    return {"data": data_list}

def send_request(image_filepath, dataset_name, reference_id="000000", model_name="openai/gpt-4o",
                 enable_reasoning=False, reasoning_tokens=10000, provider=None):
    """
    Send an image to an LLM API for robot arm pose estimation.

    Args:
        image_filepath: Path to the image file to analyze (can be string or Path object)
        dataset_name: Name of the dataset (e.g., 'panda_sim_full_view')
        reference_id: ID of the reference image to use (default: "000001")
        model_name: Model to use for inference
        enable_reasoning: Enable extended thinking/reasoning for Claude models (default: False)
        reasoning_tokens: Number of reasoning tokens budget for Claude models (default: 10000)
        provider: Specific provider to use on OpenRouter (e.g., "Novita" for novita.ai)

    Returns:
        The assistant's message response
    """
    # Set up default headers
    default_headers = {}

    # Add provider preference if specified
    if provider:
        default_headers["X-Provider-Preference"] = provider

    client = OpenAI(
        base_url="https://openrouter.ai/api/v1",
        api_key=os.getenv("OPENROUTER_API_KEY"),
        default_headers=default_headers if default_headers else None
    )

    # Convert to Path object for easier handling
    image_path = Path(image_filepath)

    if not image_path.exists():
        raise FileNotFoundError(f"Image file not found: {image_filepath}")

    # Load reference image and JSON from ./data/v1/reference/{dataset_name}/
    reference_dir = Path("./data/v1/reference") / dataset_name
    ref_image_path = reference_dir / f"{reference_id}.rgb.jpg"
    ref_json_path = reference_dir / f"{reference_id}.json"

    if not ref_image_path.exists():
        raise FileNotFoundError(f"Reference image file not found: {ref_image_path}")

    if not ref_json_path.exists():
        raise FileNotFoundError(f"Reference JSON file not found: {ref_json_path}")

    # Load reference joint angles from JSON
    with open(ref_json_path, 'r') as f:
        ref_json_data = json.load(f)

    reference_joint_angles = {joint["name"]: joint["position"] for joint in ref_json_data["sim_state"]["joints"]}

    # Read and encode query image to base64
    with open(image_path, "rb") as image_file:
        base64_image = base64.b64encode(image_file.read()).decode('utf-8')

    # Read and encode reference image to base64
    with open(ref_image_path, "rb") as reference_image_file:
        base64_reference_image = base64.b64encode(reference_image_file.read()).decode('utf-8')

    # Determine image MIME type
    extension = image_path.suffix.lower()
    mime_type = {
        '.jpg': 'image/jpeg',
        '.jpeg': 'image/jpeg',
        '.png': 'image/png',
        '.gif': 'image/gif',
        '.webp': 'image/webp'
    }.get(extension, 'image/jpeg')

    # Format reference joint angles for the prompt
    joint_angles_str = json.dumps(reference_joint_angles, indent=2)

    # Prepare API call parameters
    api_params = {
        "model": model_name,
        "messages": [
            {
                "role": "user",
                "content": [
                    {
                        "type": "text",
                        "text": f"You are a robot arm pose estimator. The following reference image has these joint angles in radians:\n\n{joint_angles_str}\n\nThe user will provide you with another image and you must estimate the joint angles in radians, the upper bound estimate and the lower bound estimate as a string of format 'angle/lower_bound_angle/upper_bound_angle'. Return ONLY a JSON object with the same structure (joint names as keys, positions in radians as values)."
                    },
                    {
                        "type": "image_url",
                        "image_url": {
                            "url": f"data:{mime_type};base64,{base64_reference_image}"
                        }
                    }
                ]
            },
            {
                "role": "user",
                "content": [
                    {
                        "type": "text",
                        "text": "Estimate the joint angles for this robot arm image:"
                    },
                    {
                        "type": "image_url",
                        "image_url": {
                            "url": f"data:{mime_type};base64,{base64_image}"
                        }
                    }
                ]
            }
        ]
    }

    # Add extended thinking for Claude models if enabled
    if enable_reasoning and "claude" in model_name.lower():
        api_params["extra_body"] = {
            "thinking": {
                "type": "enabled",
                "budget_tokens": reasoning_tokens
            }
        }

    # API call with vision
    response = client.chat.completions.create(**api_params)

    # Extract the assistant message
    return response.choices[0].message


def parse_response(response_content):
    """
    Parse the API response to extract joint angles.

    Args:
        response_content: The content string from the API response

    Returns:
        dict: Dictionary of joint_name -> {"angle": float, "lower_bound": float, "upper_bound": float}
              If format doesn't match, returns angle only: joint_name -> float
    """
    try:
        # Try to extract JSON from the response (might be wrapped in markdown code blocks)
        json_match = re.search(r'```(?:json)?\s*(\{.*?\})\s*```', response_content, re.DOTALL)
        if json_match:
            json_str = json_match.group(1)
        else:
            # Try to find JSON object directly
            json_match = re.search(r'\{.*\}', response_content, re.DOTALL)
            if json_match:
                json_str = json_match.group(0)
            else:
                json_str = response_content

        # Parse JSON
        parsed_data = json.loads(json_str)

        # Process the parsed data to extract angles
        result = {}
        for joint_name, value in parsed_data.items():
            if isinstance(value, str) and '/' in value:
                # Format: "angle/lower_bound/upper_bound"
                parts = value.split('/')
                if len(parts) == 3:
                    result[joint_name] = {
                        "angle": float(parts[0]),
                        "lower_bound": float(parts[1]),
                        "upper_bound": float(parts[2])
                    }
                else:
                    result[joint_name] = float(parts[0])
            elif isinstance(value, (int, float)):
                result[joint_name] = float(value)
            else:
                result[joint_name] = value

        return result
    except Exception as e:
        print(f"Error parsing response: {e}")
        print(f"Response content: {response_content}")
        return {}


def calculate_mean_error(predicted_joints, true_joints):
    """
    Calculate comprehensive error metrics between predicted and true joint angles.

    Args:
        predicted_joints: Dict of joint_name -> float or dict with "angle", "lower_bound", "upper_bound" keys
        true_joints: Dict of joint_name -> float (ground truth)

    Returns:
        dict: {
            "mean_error_per_joint": dict of joint_name -> error in radians,
            "mean_error_all_joints": float (mean absolute error in radians),
            "mean_error_all_joints_degrees": float (mean absolute error in degrees),
            "uncertainty_bound_per_joint": dict of joint_name -> uncertainty bound in radians,
            "mean_uncertainty_bound_all_joints": float (mean uncertainty bound in radians),
            "mean_uncertainty_bound_all_joints_degrees": float (mean uncertainty bound in degrees),
            "within_bounds_count": int (number of joints where true value is within predicted bounds),
            "within_bounds_percentage": float (percentage of joints within bounds),
            "within_bounds_per_joint": dict of joint_name -> bool (whether within bounds),
            "num_joints": int
        }
    """
    errors = {}
    uncertainty_bounds = {}
    within_bounds_per_joint = {}
    within_bounds_count = 0
    joints_with_bounds = 0

    for joint_name, true_value in true_joints.items():
        if joint_name not in predicted_joints:
            print(f"Warning: Joint '{joint_name}' not found in predictions")
            continue

        predicted_value = predicted_joints[joint_name]

        # Extract angle and bounds if it's a dict
        if isinstance(predicted_value, dict) and "angle" in predicted_value:
            angle = predicted_value["angle"]

            # Check if bounds are provided
            if "lower_bound" in predicted_value and "upper_bound" in predicted_value:
                lower_bound = predicted_value["lower_bound"]
                upper_bound = predicted_value["upper_bound"]

                # Calculate uncertainty bound (half-width of the interval)
                uncertainty_bound = (upper_bound - lower_bound) / 2.0
                uncertainty_bounds[joint_name] = uncertainty_bound

                # Check if true value is within bounds
                is_within_bounds = lower_bound <= true_value <= upper_bound
                within_bounds_per_joint[joint_name] = is_within_bounds

                if is_within_bounds:
                    within_bounds_count += 1

                joints_with_bounds += 1
        elif isinstance(predicted_value, (int, float)):
            angle = predicted_value
        else:
            print(f"Warning: Invalid prediction format for joint '{joint_name}'")
            continue

        # Calculate absolute error
        error = abs(angle - true_value)
        errors[joint_name] = error

    if not errors:
        return {
            "mean_error_per_joint": {},
            "mean_error_all_joints": 0.0,
            "mean_error_all_joints_degrees": 0.0,
            "uncertainty_bound_per_joint": {},
            "mean_uncertainty_bound_all_joints": 0.0,
            "mean_uncertainty_bound_all_joints_degrees": 0.0,
            "within_bounds_count": 0,
            "within_bounds_percentage": 0.0,
            "within_bounds_per_joint": {},
            "num_joints": 0
        }

    mean_error_rad = np.mean(list(errors.values()))
    mean_error_deg = np.degrees(mean_error_rad)

    # Calculate mean uncertainty bound
    if uncertainty_bounds:
        mean_uncertainty_bound_rad = np.mean(list(uncertainty_bounds.values()))
        mean_uncertainty_bound_deg = np.degrees(mean_uncertainty_bound_rad)
        within_bounds_percentage = (within_bounds_count / joints_with_bounds) * 100.0 if joints_with_bounds > 0 else 0.0
    else:
        mean_uncertainty_bound_rad = 0.0
        mean_uncertainty_bound_deg = 0.0
        within_bounds_percentage = 0.0

    return {
        "mean_error_per_joint": errors,
        "mean_error_all_joints": mean_error_rad,
        "mean_error_all_joints_degrees": mean_error_deg,
        "uncertainty_bound_per_joint": uncertainty_bounds,
        "mean_uncertainty_bound_all_joints": mean_uncertainty_bound_rad,
        "mean_uncertainty_bound_all_joints_degrees": mean_uncertainty_bound_deg,
        "within_bounds_count": within_bounds_count,
        "within_bounds_percentage": within_bounds_percentage,
        "within_bounds_per_joint": within_bounds_per_joint,
        "num_joints": len(errors)
    }


def process_sample(test_sample, dataset_name, model_name, sample_idx, total_samples,
                   enable_reasoning=False, reasoning_tokens=10000, provider=None):
    """
    Process a single sample: send to API, parse response, calculate metrics, and save results.

    Returns:
        tuple: (sample_id, error_metrics, success) where success is a boolean
    """
    sample_id = test_sample['id']
    try:
        # Save test image temporarily to send to API
        test_temp_path = f"./temp_test_{sample_id}.jpg"
        test_sample['image'].save(test_temp_path)

        # Send to API (reference is automatically loaded from ./data/v1/reference/{dataset_name}/)
        response = send_request(
            image_filepath=test_temp_path,
            dataset_name=dataset_name,
            model_name=model_name,
            enable_reasoning=enable_reasoning,
            reasoning_tokens=reasoning_tokens,
            provider=provider
        )

        # Parse the response
        predicted_joints = parse_response(response.content)

        if not predicted_joints:
            return sample_id, None, False

        # Calculate mean error
        error_metrics = calculate_mean_error(predicted_joints, test_sample['joint_angles'])

        # Save metrics to log file (convert numpy types to Python types for JSON serialization)
        log_data = {
            "sample_id": int(sample_id),
            "dataset_name": dataset_name,
            "model_name": model_name,
            "enable_reasoning": enable_reasoning,
            "reasoning_tokens": reasoning_tokens if enable_reasoning else None,
            "provider": provider,
            "summary_metrics": {
                "mean_error_all_joints_radians": float(error_metrics['mean_error_all_joints']),
                "mean_error_all_joints_degrees": float(error_metrics['mean_error_all_joints_degrees']),
                "mean_uncertainty_bound_all_joints_radians": float(error_metrics['mean_uncertainty_bound_all_joints']),
                "mean_uncertainty_bound_all_joints_degrees": float(error_metrics['mean_uncertainty_bound_all_joints_degrees']),
                "within_bounds_count": int(error_metrics['within_bounds_count']),
                "within_bounds_percentage": float(error_metrics['within_bounds_percentage']),
                "num_joints": int(error_metrics['num_joints'])
            },
            "per_joint_metrics": {
                "mean_error_per_joint_radians": {k: float(v) for k, v in error_metrics['mean_error_per_joint'].items()},
                "uncertainty_bound_per_joint_radians": {k: float(v) for k, v in error_metrics['uncertainty_bound_per_joint'].items()}
            },
            "ground_truth": test_sample['joint_angles'],
            "predictions": predicted_joints,
            "raw_response": response.content
        }

        # Create log filename with sanitized model name
        model_name_safe = model_name.replace('/', '_').replace(':', '_')
        log_file = f"./logs/{dataset_name}_{model_name_safe}_sample_{sample_id:06d}_metrics.json"
        os.makedirs("./logs", exist_ok=True)

        with open(log_file, 'w') as f:
            json.dump(log_data, f, indent=2)

        return sample_id, error_metrics, True

    except Exception as e:
        print(f"\n❌ Error processing sample {sample_id}: {e}")
        import traceback
        traceback.print_exc()
        return sample_id, None, False


def main():
    # Parse command-line arguments
    parser = argparse.ArgumentParser(description='Robot Arm Pose Estimation using Vision LLMs')
    parser.add_argument(
        '--dataset_name', '--dataset',
        type=str,
        default='panda_sim_full_view',
        choices=['panda_orb_full_view', 'panda_realsense_full_view', 'panda_sim_full_view'],
        help='Name of the dataset to use (default: panda_sim_full_view)'
    )
    parser.add_argument(
        '--model_name', '--model',
        type=str,
        default='openai/gpt-4o',
        help='Model name for inference (default: openai/gpt-4o)'
    )
    parser.add_argument(
        '--sample_id',
        type=int,
        default=None,
        help='Specific sample ID to test (default: first sample in dataset)'
    )
    parser.add_argument(
        '--num_threads',
        type=int,
        default=20,
        help='Number of threads for parallel processing (default: 20)'
    )
    parser.add_argument(
        '--enable_reasoning',
        action='store_true',
        help='Enable extended thinking/reasoning for Claude models (adds reasoning tokens)'
    )
    parser.add_argument(
        '--reasoning_tokens',
        type=int,
        default=10000,
        help='Number of reasoning tokens budget for Claude models (default: 10000)'
    )
    parser.add_argument(
        '--provider',
        type=str,
        default=None,
        help='Specific provider to use on OpenRouter (e.g., "Novita" for novita.ai)'
    )
    parser.add_argument(
        '--full_dataset',
        action='store_true',
        help='Run on entire dataset instead of just first 5 samples'
    )

    args = parser.parse_args()

    dataset_name = args.dataset_name
    model_name = args.model_name

    # Load dataset
    dataset = load_data(dataset_name)
    print(f"Loaded {len(dataset['data'])} samples from {dataset_name}")
    print(f"Model: {model_name}")

    if len(dataset['data']) < 1:
        print("Need at least 1 sample in dataset")
        return

    # Determine samples to evaluate
    if args.sample_id is not None:
        # Evaluate specific sample
        test_samples = []
        for sample in dataset['data']:
            if sample['id'] == args.sample_id:
                test_samples = [sample]
                break
        if not test_samples:
            print(f"Error: Sample ID {args.sample_id} not found in dataset")
            return
    elif args.full_dataset:
        # Evaluate entire dataset
        test_samples = dataset['data']
        print(f"\nEvaluating entire dataset ({len(test_samples)} samples)...")
    else:
        # Evaluate first 5 samples
        num_samples = min(5, len(dataset['data']))
        test_samples = dataset['data'][:num_samples]
        print(f"\nEvaluating first {num_samples} samples...")

    # Storage for aggregate metrics
    all_sample_metrics = []
    sample_results = []  # Store (sample_id, metrics) pairs
    num_threads = args.num_threads
    enable_reasoning = args.enable_reasoning
    reasoning_tokens = args.reasoning_tokens
    provider = args.provider

    # Print configuration
    print(f"\nConfiguration:")
    print(f"  Model: {model_name}")
    print(f"  Dataset: {dataset_name}")
    print(f"  Samples: {len(test_samples)}")
    print(f"  Threads: {num_threads}")
    if enable_reasoning:
        print(f"  Reasoning: Enabled (budget: {reasoning_tokens} tokens)")
    if provider:
        print(f"  Provider: {provider}")

    print(f"\nProcessing {len(test_samples)} samples...")

    # Process samples in parallel with progress bar
    with ThreadPoolExecutor(max_workers=num_threads) as executor:
        # Submit all tasks
        futures = {
            executor.submit(process_sample, sample, dataset_name, model_name, idx, len(test_samples),
                          enable_reasoning, reasoning_tokens, provider): sample
            for idx, sample in enumerate(test_samples, 1)
        }

        # Process results as they complete with progress bar
        with tqdm(total=len(test_samples), desc="Processing samples", unit="sample") as pbar:
            for future in as_completed(futures):
                sample = futures[future]
                try:
                    sample_id, error_metrics, success = future.result()
                    if success and error_metrics:
                        all_sample_metrics.append(error_metrics)
                        sample_results.append((sample_id, error_metrics))
                    pbar.update(1)
                except Exception as e:
                    pbar.write(f"❌ Error with sample {sample['id']}: {e}")
                    pbar.update(1)

    # Print aggregate metrics across all samples
    if all_sample_metrics:
        print(f"\n\n{'#'*60}")
        print(f"# AGGREGATE METRICS ACROSS {len(all_sample_metrics)} SAMPLES")
        print(f"{'#'*60}")

        avg_mean_error = np.mean([m['mean_error_all_joints'] for m in all_sample_metrics])
        avg_uncertainty_bound = np.mean([m['mean_uncertainty_bound_all_joints'] for m in all_sample_metrics])
        avg_within_bounds_pct = np.mean([m['within_bounds_percentage'] for m in all_sample_metrics])

        print(f"\nAll Joints:")
        print(f"  Average Mean Error: {avg_mean_error:.6f} radians ({np.degrees(avg_mean_error):.4f} degrees)")
        print(f"  Average Uncertainty Bound: {avg_uncertainty_bound:.6f} radians ({np.degrees(avg_uncertainty_bound):.4f} degrees)")
        print(f"  Average Within Bounds: {avg_within_bounds_pct:.2f}%")

        # Calculate metrics for arm joints only (exclude hand and finger joints)
        def is_arm_joint(joint_name):
            """Check if joint is an arm joint (not hand or finger)"""
            joint_lower = joint_name.lower()
            # Exclude hand_joint and finger_joint, but allow "arm_hand" in the path
            return 'hand_joint' not in joint_lower and 'finger' not in joint_lower

        # Calculate arm-only aggregate metrics
        arm_joint_errors = []
        arm_joint_uncertainty_bounds = []
        arm_joint_within_bounds_count = 0
        arm_joint_within_bounds_total = 0

        for metrics in all_sample_metrics:
            # Get arm joint errors
            for joint_name, error in metrics['mean_error_per_joint'].items():
                if is_arm_joint(joint_name):
                    arm_joint_errors.append(error)

            # Get arm joint uncertainty bounds
            for joint_name, bound in metrics['uncertainty_bound_per_joint'].items():
                if is_arm_joint(joint_name):
                    arm_joint_uncertainty_bounds.append(bound)

            # Get arm joint within bounds
            for joint_name, is_within in metrics.get('within_bounds_per_joint', {}).items():
                if is_arm_joint(joint_name):
                    arm_joint_within_bounds_total += 1
                    if is_within:
                        arm_joint_within_bounds_count += 1

        if arm_joint_errors:
            avg_arm_error = np.mean(arm_joint_errors)
            avg_arm_uncertainty = np.mean(arm_joint_uncertainty_bounds) if arm_joint_uncertainty_bounds else 0.0
            avg_arm_within_bounds_pct = (arm_joint_within_bounds_count / arm_joint_within_bounds_total * 100.0) if arm_joint_within_bounds_total > 0 else 0.0

            print(f"\nArm Joints Only (excluding hand & finger joints):")
            print(f"  Average Mean Error: {avg_arm_error:.6f} radians ({np.degrees(avg_arm_error):.4f} degrees)")
            print(f"  Average Uncertainty Bound: {avg_arm_uncertainty:.6f} radians ({np.degrees(avg_arm_uncertainty):.4f} degrees)")
            print(f"  Average Within Bounds: {avg_arm_within_bounds_pct:.2f}%")

        # Calculate per-joint aggregate metrics
        per_joint_errors = {}
        per_joint_uncertainty_bounds = {}
        per_joint_within_bounds_count = {}

        # Collect all joint names
        all_joint_names = set()
        for metrics in all_sample_metrics:
            all_joint_names.update(metrics['mean_error_per_joint'].keys())

        # Calculate aggregates for each joint
        for joint_name in all_joint_names:
            # Collect errors for this joint across all samples
            joint_errors = [m['mean_error_per_joint'].get(joint_name, None) for m in all_sample_metrics]
            joint_errors = [e for e in joint_errors if e is not None]

            if joint_errors:
                per_joint_errors[joint_name] = {
                    "average_error_radians": float(np.mean(joint_errors)),
                    "average_error_degrees": float(np.degrees(np.mean(joint_errors)))
                }

            # Collect uncertainty bounds for this joint across all samples
            joint_bounds = [m['uncertainty_bound_per_joint'].get(joint_name, None) for m in all_sample_metrics]
            joint_bounds = [b for b in joint_bounds if b is not None]

            if joint_bounds:
                per_joint_uncertainty_bounds[joint_name] = {
                    "average_uncertainty_bound_radians": float(np.mean(joint_bounds)),
                    "average_uncertainty_bound_degrees": float(np.degrees(np.mean(joint_bounds)))
                }

        # Calculate percentage of times within bounds for each joint
        for joint_name in all_joint_names:
            within_count = 0
            total_count = 0

            for metrics in all_sample_metrics:
                # Check if this joint has within_bounds info in this sample
                if joint_name in metrics.get('within_bounds_per_joint', {}):
                    total_count += 1
                    if metrics['within_bounds_per_joint'][joint_name]:
                        within_count += 1

            per_joint_within_bounds_count[joint_name] = {
                "within_bounds_count": within_count,
                "total_samples": total_count,
                "percentage": (within_count / total_count * 100.0) if total_count > 0 else 0.0
            }

        print(f"\n{'='*60}")
        print("PER-JOINT AGGREGATE METRICS")
        print(f"{'='*60}")

        # Separate arm joints from hand/finger joints for display
        arm_joints = {k: v for k, v in per_joint_errors.items() if is_arm_joint(k)}
        hand_finger_joints = {k: v for k, v in per_joint_errors.items() if not is_arm_joint(k)}

        print("\nAverage Error Per Joint (Arm Joints):")
        for joint_name in sorted(arm_joints.keys()):
            metrics = per_joint_errors[joint_name]
            print(f"  {joint_name}: {metrics['average_error_radians']:.6f} rad ({metrics['average_error_degrees']:.4f} deg)")

        if hand_finger_joints:
            print("\nAverage Error Per Joint (Hand & Finger Joints):")
            for joint_name in sorted(hand_finger_joints.keys()):
                metrics = per_joint_errors[joint_name]
                print(f"  {joint_name}: {metrics['average_error_radians']:.6f} rad ({metrics['average_error_degrees']:.4f} deg)")

        if per_joint_uncertainty_bounds:
            arm_bounds = {k: v for k, v in per_joint_uncertainty_bounds.items() if is_arm_joint(k)}
            hand_finger_bounds = {k: v for k, v in per_joint_uncertainty_bounds.items() if not is_arm_joint(k)}

            print("\nAverage Uncertainty Bound Per Joint (Arm Joints):")
            for joint_name in sorted(arm_bounds.keys()):
                metrics = per_joint_uncertainty_bounds[joint_name]
                print(f"  {joint_name}: ±{metrics['average_uncertainty_bound_radians']:.6f} rad (±{metrics['average_uncertainty_bound_degrees']:.4f} deg)")

            if hand_finger_bounds:
                print("\nAverage Uncertainty Bound Per Joint (Hand & Finger Joints):")
                for joint_name in sorted(hand_finger_bounds.keys()):
                    metrics = per_joint_uncertainty_bounds[joint_name]
                    print(f"  {joint_name}: ±{metrics['average_uncertainty_bound_radians']:.6f} rad (±{metrics['average_uncertainty_bound_degrees']:.4f} deg)")

        if per_joint_within_bounds_count:
            arm_within = {k: v for k, v in per_joint_within_bounds_count.items() if is_arm_joint(k)}
            hand_finger_within = {k: v for k, v in per_joint_within_bounds_count.items() if not is_arm_joint(k)}

            print("\nPercentage Within Bounds Per Joint (Arm Joints):")
            for joint_name in sorted(arm_within.keys()):
                metrics = per_joint_within_bounds_count[joint_name]
                if metrics['total_samples'] > 0:
                    print(f"  {joint_name}: {metrics['within_bounds_count']}/{metrics['total_samples']} ({metrics['percentage']:.2f}%)")

            if hand_finger_within:
                print("\nPercentage Within Bounds Per Joint (Hand & Finger Joints):")
                for joint_name in sorted(hand_finger_within.keys()):
                    metrics = per_joint_within_bounds_count[joint_name]
                    if metrics['total_samples'] > 0:
                        print(f"  {joint_name}: {metrics['within_bounds_count']}/{metrics['total_samples']} ({metrics['percentage']:.2f}%)")

        # Save aggregate metrics
        aggregate_log = {
            "dataset_name": dataset_name,
            "model_name": model_name,
            "enable_reasoning": enable_reasoning,
            "reasoning_tokens": reasoning_tokens if enable_reasoning else None,
            "provider": provider,
            "num_samples_evaluated": len(all_sample_metrics),
            "aggregate_metrics": {
                "all_joints": {
                    "average_mean_error_radians": float(avg_mean_error),
                    "average_mean_error_degrees": float(np.degrees(avg_mean_error)),
                    "average_uncertainty_bound_radians": float(avg_uncertainty_bound),
                    "average_uncertainty_bound_degrees": float(np.degrees(avg_uncertainty_bound)),
                    "average_within_bounds_percentage": float(avg_within_bounds_pct)
                },
                "arm_joints_only": {
                    "average_mean_error_radians": float(avg_arm_error) if arm_joint_errors else 0.0,
                    "average_mean_error_degrees": float(np.degrees(avg_arm_error)) if arm_joint_errors else 0.0,
                    "average_uncertainty_bound_radians": float(avg_arm_uncertainty) if arm_joint_errors else 0.0,
                    "average_uncertainty_bound_degrees": float(np.degrees(avg_arm_uncertainty)) if arm_joint_errors else 0.0,
                    "average_within_bounds_percentage": float(avg_arm_within_bounds_pct) if arm_joint_errors else 0.0
                }
            },
            "per_joint_aggregate_metrics": {
                "average_error_per_joint": per_joint_errors,
                "average_uncertainty_bound_per_joint": per_joint_uncertainty_bounds,
                "within_bounds_percentage_per_joint": per_joint_within_bounds_count
            },
            "individual_sample_summaries": [
                {
                    "sample_id": int(sample_id),
                    "mean_error_radians": float(metrics['mean_error_all_joints']),
                    "mean_error_degrees": float(metrics['mean_error_all_joints_degrees']),
                    "within_bounds_percentage": float(metrics['within_bounds_percentage'])
                }
                for sample_id, metrics in sample_results
            ]
        }

        model_name_safe = model_name.replace('/', '_').replace(':', '_')
        aggregate_log_file = f"./logs/{dataset_name}_{model_name_safe}_aggregate_metrics.json"

        with open(aggregate_log_file, 'w') as f:
            json.dump(aggregate_log, f, indent=2)

        print(f"\nAggregate metrics saved to: {aggregate_log_file}")


if __name__ == "__main__":
    main()
