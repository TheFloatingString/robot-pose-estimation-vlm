#!/usr/bin/env python3
"""
Calculate aggregate metrics for arm joints only from existing aggregate logs.
Excludes hand and finger joints from the calculations.
"""

import json
import sys
from pathlib import Path
import numpy as np


def is_arm_joint(joint_name):
    """Check if joint is an arm joint (not hand or finger)"""
    joint_lower = joint_name.lower()
    # Exclude hand_joint and finger_joint, but allow "arm_hand" in the path
    return 'hand_joint' not in joint_lower and 'finger' not in joint_lower


def calculate_arm_only_metrics(aggregate_file_path):
    """
    Calculate arm-joints-only metrics from an aggregate metrics JSON file.

    Args:
        aggregate_file_path: Path to the aggregate metrics JSON file

    Returns:
        dict: Arm-only aggregate metrics
    """
    # Load the aggregate file
    with open(aggregate_file_path, 'r') as f:
        data = json.load(f)

    print(f"Processing: {aggregate_file_path}")
    print(f"Dataset: {data['dataset_name']}")
    print(f"Model: {data['model_name']}")
    print(f"Samples evaluated: {data['num_samples_evaluated']}")

    # Get per-joint metrics
    per_joint_metrics = data.get('per_joint_aggregate_metrics', {})
    avg_error_per_joint = per_joint_metrics.get('average_error_per_joint', {})
    avg_uncertainty_per_joint = per_joint_metrics.get('average_uncertainty_bound_per_joint', {})
    within_bounds_per_joint = per_joint_metrics.get('within_bounds_percentage_per_joint', {})

    # Filter for arm joints only
    arm_joint_errors = {}
    arm_joint_uncertainties = {}
    arm_joint_within_bounds = {}

    for joint_name, metrics in avg_error_per_joint.items():
        if is_arm_joint(joint_name):
            arm_joint_errors[joint_name] = metrics

    for joint_name, metrics in avg_uncertainty_per_joint.items():
        if is_arm_joint(joint_name):
            arm_joint_uncertainties[joint_name] = metrics

    for joint_name, metrics in within_bounds_per_joint.items():
        if is_arm_joint(joint_name):
            arm_joint_within_bounds[joint_name] = metrics

    # Calculate aggregates for arm joints
    if arm_joint_errors:
        # Average error across all arm joints
        all_errors_rad = [m['average_error_radians'] for m in arm_joint_errors.values()]
        avg_error_rad = np.mean(all_errors_rad)
        avg_error_deg = np.degrees(avg_error_rad)

        # Average uncertainty across all arm joints
        all_uncertainties_rad = [m['average_uncertainty_bound_radians'] for m in arm_joint_uncertainties.values()]
        avg_uncertainty_rad = np.mean(all_uncertainties_rad) if all_uncertainties_rad else 0.0
        avg_uncertainty_deg = np.degrees(avg_uncertainty_rad)

        # Average within bounds percentage across all arm joints
        all_within_bounds_pct = [m['percentage'] for m in arm_joint_within_bounds.values()]
        avg_within_bounds_pct = np.mean(all_within_bounds_pct) if all_within_bounds_pct else 0.0

        # Total within bounds count
        total_within_count = sum(m['within_bounds_count'] for m in arm_joint_within_bounds.values())
        total_samples = sum(m['total_samples'] for m in arm_joint_within_bounds.values())

        arm_only_metrics = {
            "num_arm_joints": len(arm_joint_errors),
            "average_mean_error_radians": float(avg_error_rad),
            "average_mean_error_degrees": float(avg_error_deg),
            "average_uncertainty_bound_radians": float(avg_uncertainty_rad),
            "average_uncertainty_bound_degrees": float(avg_uncertainty_deg),
            "average_within_bounds_percentage": float(avg_within_bounds_pct),
            "total_within_bounds_count": int(total_within_count),
            "total_samples_with_bounds": int(total_samples),
            "arm_joints_included": list(arm_joint_errors.keys()),
            "excluded_joints": [j for j in avg_error_per_joint.keys() if not is_arm_joint(j)]
        }

        # Print results
        print("\n" + "="*60)
        print("ARM JOINTS ONLY METRICS")
        print("="*60)
        print(f"\nNumber of arm joints: {arm_only_metrics['num_arm_joints']}")
        print(f"\nAverage Mean Error:")
        print(f"  {arm_only_metrics['average_mean_error_radians']:.6f} radians")
        print(f"  {arm_only_metrics['average_mean_error_degrees']:.4f} degrees")
        print(f"\nAverage Uncertainty Bound:")
        print(f"  ±{arm_only_metrics['average_uncertainty_bound_radians']:.6f} radians")
        print(f"  ±{arm_only_metrics['average_uncertainty_bound_degrees']:.4f} degrees")
        print(f"\nWithin Bounds Performance:")
        print(f"  {arm_only_metrics['average_within_bounds_percentage']:.2f}%")
        print(f"  ({arm_only_metrics['total_within_bounds_count']}/{arm_only_metrics['total_samples_with_bounds']} total)")

        print(f"\nArm joints included:")
        for joint in sorted(arm_only_metrics['arm_joints_included']):
            print(f"  {joint}")

        if arm_only_metrics['excluded_joints']:
            print(f"\nExcluded joints:")
            for joint in sorted(arm_only_metrics['excluded_joints']):
                print(f"  {joint}")

        print("\n" + "="*60)
        print("PER-JOINT BREAKDOWN (ARM JOINTS ONLY)")
        print("="*60)

        print("\nAverage Error per Joint:")
        for joint_name in sorted(arm_joint_errors.keys()):
            metrics = arm_joint_errors[joint_name]
            print(f"  {joint_name}:")
            print(f"    {metrics['average_error_radians']:.6f} rad ({metrics['average_error_degrees']:.4f} deg)")

        if arm_joint_uncertainties:
            print("\nAverage Uncertainty Bound per Joint:")
            for joint_name in sorted(arm_joint_uncertainties.keys()):
                metrics = arm_joint_uncertainties[joint_name]
                print(f"  {joint_name}:")
                print(f"    ±{metrics['average_uncertainty_bound_radians']:.6f} rad (±{metrics['average_uncertainty_bound_degrees']:.4f} deg)")

        if arm_joint_within_bounds:
            print("\nWithin Bounds per Joint:")
            for joint_name in sorted(arm_joint_within_bounds.keys()):
                metrics = arm_joint_within_bounds[joint_name]
                print(f"  {joint_name}:")
                print(f"    {metrics['within_bounds_count']}/{metrics['total_samples']} ({metrics['percentage']:.2f}%)")

        return arm_only_metrics
    else:
        print("\nNo arm joints found in the data!")
        return None


def main():
    if len(sys.argv) < 2:
        print("Usage: python calculate_arm_only_metrics.py <path_to_aggregate_json>")
        print("\nExample:")
        print("  python calculate_arm_only_metrics.py logs/panda_sim_full_view_openai_gpt-5.1_aggregate_metrics.json")
        sys.exit(1)

    aggregate_file = Path(sys.argv[1])

    if not aggregate_file.exists():
        print(f"Error: File not found: {aggregate_file}")
        sys.exit(1)

    arm_metrics = calculate_arm_only_metrics(aggregate_file)

    if arm_metrics:
        # Save the arm-only metrics to a new file
        output_file = aggregate_file.parent / f"{aggregate_file.stem}_arm_only.json"
        with open(output_file, 'w') as f:
            json.dump(arm_metrics, f, indent=2)

        print(f"\n[SUCCESS] Arm-only metrics saved to: {output_file}")


if __name__ == "__main__":
    main()
