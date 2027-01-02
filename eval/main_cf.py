import collections
import dataclasses
import faulthandler
import logging
import math
import pathlib
import json
from typing import Dict, List, Literal, Optional
import os

import imageio
from libero.libero import benchmark
from libero.libero import get_libero_path
from libero.libero.envs import OffScreenRenderEnv
try:
    # Optional import for segmentation-enabled env
    from libero.libero.envs import SegmentationRenderEnv  # type: ignore
except Exception:  # pragma: no cover - optional
    SegmentationRenderEnv = None  # type: ignore
import numpy as np
from openpi_client import image_tools
from openpi_client import websocket_client_policy as _websocket_client_policy
import tqdm
import tyro
from datetime import datetime

if __package__:
    from . import task_outcome_metrics as _task_metrics
else:
    import task_outcome_metrics as _task_metrics

LIBERO_DUMMY_ACTION = [0.0] * 6 + [-1.0]
LIBERO_ENV_RESOLUTION = 256  # resolution used to render training data
InputModality = Literal["language", "vision", "vision_language"]
PolicyMode = Literal["normal", "cag_tf", "cag_va"]


@dataclasses.dataclass
class Args:
    #################################################################################################################
    # Model server parameters
    #################################################################################################################
    host: str = "0.0.0.0"
    port: int = 8000
    resize_size: int = 224
    replan_steps: int = 5
    hide_grasped_object: bool = True
    starting_task_id: int = 0
    num_tasks: Optional[int] = None
    init_state_start: int = 0
    # auto keeps ordinary servers unchanged. paired compares baseline and
    # guided serially on the same initial states with one guided server.
    guidance_arm: str = "auto"
    # Pick scorer only. Defaults to pick_complete for existing scorer runs.
    guidance_stop: Optional[Literal["pick_complete", "first_close"]] = None
    # Check the pi05 CAG/PSG server before creating rollout files.
    expected_method: Optional[Literal["cag_tf", "psg", "psg_g", "psg_d"]] = None
    # Optional limit on guided policy actions, excluding simulator warm-up.
    # With first_close, zero means no additional limit.
    guidance_max_steps: int = 0
    expected_guidance_strength: Optional[float] = None
    expected_scorer_sha256: Optional[str] = None
    # Dedicated Train6 simulator diagnostic only. Ordinary evaluation never supplies geometry.
    oracle_plan: Optional[str] = None
    # Pause between queries, check Linux memory/taint and use a single encoder thread.
    low_load: bool = False
    # Validate server-side masking; observations and prompts are not changed here.
    expected_modality: Optional[InputModality] = None
    # Verify the server's inference mode; this does not switch the server's policy.
    expected_policy_mode: Optional[PolicyMode] = None

    #################################################################################################################
    # LIBERO environment-specific parameters
    #################################################################################################################
    task_suite_name: str = (
        "libero_cf_long"  # Also supports libero_cf_probe (alias: libero-cf-probe).
    )
    num_steps_wait: int = 10  # Number of steps to wait for objects to stabilize i n sim
    num_trials_per_task: int = 50  # Number of rollouts per task

    #################################################################################################################
    # Utils
    #################################################################################################################
    seed: int = 7  # Random Seed (for reproducibility)
    # Output subdirectory under rollouts; defaults to the server's model_type.
    model_name: Optional[str] = None
    use_custom_conditions: bool = True
    # Stop before scoring an episode whose rollout raised an exception.
    stop_on_error: bool = False


def _resolve_model_name(server_metadata: Dict, model_name: Optional[str]) -> str:
    """Choose a single directory name for grouping evaluation runs by model."""
    if model_name is None:
        metadata = server_metadata if isinstance(server_metadata, dict) else {}
        model_name = metadata.get("model_type") or "unknown_model"
    if (
        not isinstance(model_name, str)
        or not model_name.strip()
        or model_name in (".", "..")
        or "/" in model_name
        or "\\" in model_name
    ):
        raise ValueError("model_name must be a non-empty directory name, such as 'pi05'.")
    return model_name


def _resolve_policy_mode(
    server_metadata: Dict, expected_policy_mode: Optional[PolicyMode]
) -> Optional[PolicyMode]:
    """Record only explicitly reported modes, and reject an unexpected server."""
    modes = ("normal", "cag_tf", "cag_va")
    if expected_policy_mode is not None and expected_policy_mode not in modes:
        raise ValueError(f"Unsupported expected policy mode: {expected_policy_mode!r}")
    metadata = server_metadata if isinstance(server_metadata, dict) else {}
    mode = metadata.get("policy_mode")
    if mode is not None and mode not in modes:
        raise ValueError(f"Unsupported server policy_mode: {mode!r}")
    if expected_policy_mode is not None and mode != expected_policy_mode:
        raise ValueError(
            f"Server policy mode validation failed: expected {expected_policy_mode!r}, got {mode!r}. "
            "Set --policy_mode on the OpenVLA server to the expected mode."
        )
    return mode


def _resolve_input_modality(
    server_metadata: Dict, expected_modality: Optional[InputModality]
) -> Optional[InputModality]:
    """Only label a run when its model-specific modality contract is verified."""
    masks_by_modality = {
        "language": {"mask_language_tokens": False, "mask_vision_tokens": True},
        "vision": {"mask_language_tokens": True, "mask_vision_tokens": False},
        "vision_language": {"mask_language_tokens": False, "mask_vision_tokens": False},
    }
    if expected_modality is not None and expected_modality not in masks_by_modality:
        raise ValueError(f"Unsupported expected modality: {expected_modality!r}")

    metadata = server_metadata if isinstance(server_metadata, dict) else {}
    if metadata.get("policy_mode") in ("cag_tf", "cag_va"):
        if expected_modality is not None:
            raise ValueError(
                "CAG combines two input branches and cannot be checked as a single input modality. "
                "Use --args.expected_policy_mode instead of --args.expected_modality."
            )
        return None
    modality = metadata.get("input_modality")
    is_openvla = metadata.get("model_type") == "openvla_oft"
    errors = []
    if not isinstance(modality, str) or modality not in masks_by_modality:
        errors.append(f"input_modality must be one of {tuple(masks_by_modality)}, got {modality!r}")
    else:
        for key, expected_mask in masks_by_modality[modality].items():
            # OpenVLA removes the instruction text; it does not mask language tokens.
            if is_openvla and key == "mask_language_tokens":
                key = "empty_language"
            actual_mask = metadata.get(key)
            if type(actual_mask) is not bool or actual_mask != expected_mask:
                errors.append(f"{key} must be {expected_mask!r} for {modality!r}, got {actual_mask!r}")

        if is_openvla:
            vision_masked = masks_by_modality[modality]["mask_vision_tokens"]
            expected_fields = {
                "language_ablation_method": "empty_prompt" if modality == "vision" else "none",
                "vision_ablation_method": "attention_mask" if vision_masked else "none",
                "vision_mask_scope": "inserted_patch_span" if vision_masked else "none",
            }
            use_proprio = metadata.get("use_proprio")
            if type(use_proprio) is not bool:
                errors.append(f"use_proprio must be a bool, got {use_proprio!r}")
            else:
                # The existing OpenVLA mask also hides the appended proprio token.
                state_visible = use_proprio and not vision_masked
                actual_visible = metadata.get("state_input_visible")
                if type(actual_visible) is not bool or actual_visible != state_visible:
                    errors.append(f"state_input_visible must be {state_visible!r}, got {actual_visible!r}")
                expected_fields["state_input_mode"] = "continuous" if state_visible else "none"
            for key, expected_value in expected_fields.items():
                actual_value = metadata.get(key)
                if actual_value != expected_value:
                    errors.append(f"{key} must be {expected_value!r}, got {actual_value!r}")

    expected_backend = "pytorch" if is_openvla else "jax"
    if metadata.get("model_backend") != expected_backend:
        errors.append(f"model_backend must be {expected_backend!r}, got {metadata.get('model_backend')!r}")
    if expected_modality is not None:
        if modality != expected_modality:
            errors.append(f"expected input_modality={expected_modality!r}, got {modality!r}")
        if errors:
            raise ValueError("Server modality validation failed: " + "; ".join(errors))
    elif errors:
        logging.warning("Server modality is unverified; recording input_modality=null: %s", "; ".join(errors))
        return None
    return modality


def _json_metadata_default(value):
    """Preserve NumPy metadata received through msgpack as JSON values."""
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    raise TypeError(f"Object of type {type(value).__name__} is not JSON serializable")


def _write_outcome_summary(save_path, suite_name, task_summaries, grasp_metrics=None):
    """Persist completed episodes before exporting optional media."""
    path = pathlib.Path(save_path) / "metrics_summary.json"
    temporary = path.with_suffix(".json.tmp")
    summary = _task_metrics.summarize_run(suite_name, task_summaries)
    if grasp_metrics is not None:
        summary["grasp"] = grasp_metrics.summary()
    temporary.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    temporary.replace(path)


def _format_metric_rate(value):
    return "N/A" if value is None else f"{100 * value:.1f}%"


def _log_task_outcomes(summary):
    following, deviation = summary["following"], summary["deviation"]
    logging.info(
        "[Metrics] following success=%s touch=%s; deviation success=%s touch-rate SUM=%s; counts=%s",
        _format_metric_rate(following["success_rate"]), _format_metric_rate(following["touch_rate"]),
        _format_metric_rate(deviation["success_rate"]), _format_metric_rate(deviation["touch_rate_sum"]),
        summary["counts"],
    )
    for condition, result in deviation["by_goal"].items():
        logging.info(
            "[Deviation%s] %s - success=%s touch=%s",
            " / ORIGINAL TRAINING" if result["is_original_training_goal"] else "", condition,
            _format_metric_rate(result["success_rate"]), _format_metric_rate(result["touch_rate"]),
        )


def eval_libero(args: Args) -> Optional[Dict]:
    if args.oracle_plan is not None and args.guidance_arm != "guided":
        raise ValueError("Train6 Oracle requires an explicit guided arm")
    if args.guidance_arm == "paired":
        if __package__:
            from .online_pick_guidance import run_pair
        else:
            from online_pick_guidance import run_pair
        return run_pair(args, eval_libero)
    if args.init_state_start < 0 or args.num_trials_per_task < 1 or args.starting_task_id < 0:
        raise ValueError("Use nonnegative start indices and at least one trial")
    if args.low_load:
        import time
        if __package__:
            from .collect_pick_data import _check_linux_host
        else:
            from collect_pick_data import _check_linux_host
        _check_linux_host()
        args = dataclasses.replace(args, stop_on_error=True)
    # Set random seed
    np.random.seed(args.seed)

    # Initialize LIBERO task suite
    benchmark_dict = benchmark.get_benchmark_dict()
    task_suite = benchmark_dict[args.task_suite_name]()
    # Resolve aliases before looking up condition files and naming rollout directories.
    args = dataclasses.replace(args, task_suite_name=task_suite.name)
    num_tasks_in_suite = task_suite.n_tasks
    if args.num_tasks is not None and not 1 <= args.num_tasks <= num_tasks_in_suite - args.starting_task_id:
        raise ValueError("Requested task range exceeds suite")
    logging.info(f"Task suite: {args.task_suite_name}")
    logging.info(f"Number of tasks in suite: {num_tasks_in_suite}")

    # Validate the handshake before creating outputs or launching simulator rollouts.
    client = _websocket_client_policy.WebsocketClientPolicy(args.host, args.port)
    server_metadata = client.get_server_metadata()
    policy_mode = _resolve_policy_mode(server_metadata, args.expected_policy_mode)
    input_modality = _resolve_input_modality(server_metadata, args.expected_modality)
    model_name = _resolve_model_name(server_metadata, args.model_name)

    # The new result contract applies only to the three approved suites and
    # requires their complete candidate catalog. Other protocols stay separate.
    conditions_db = _load_custom_conditions_db(args.task_suite_name) if args.use_custom_conditions else None
    outcome_metrics_enabled = args.use_custom_conditions and args.task_suite_name in (
        "libero_cf_object", "libero_cf_spatial", "libero_cf_ood",
    )
    online_arm = None
    online_records = []
    method_settings = grasp_metrics = None
    method_run = args.expected_method is not None or (
        isinstance(server_metadata, dict) and "inference_method" in server_metadata
    )
    if not method_run and args.guidance_stop is None:
        args = dataclasses.replace(args, guidance_stop="pick_complete")
    if not method_run and (
        args.guidance_arm != "auto"
        or args.guidance_stop != "pick_complete"
        or args.guidance_max_steps
        or args.expected_guidance_strength is not None
        or args.expected_scorer_sha256 is not None
        or (isinstance(server_metadata, dict) and server_metadata.get("guidance_stop"))
    ):
        if __package__:
            from . import online_pick_guidance as online
        else:
            import online_pick_guidance as online
        online_arm = online.check_server(args, server_metadata, outcome_metrics_enabled)
        online_settings = online.effective_settings(server_metadata, args.guidance_stop, args.guidance_max_steps)
    oracle = None
    if args.oracle_plan is not None:
        import sys
        from eval.train6_oracle_client import Oracle
        if online_arm != "guided":
            raise ValueError("Expected the dedicated Oracle XY server")
        oracle = Oracle(sys.modules[__name__], args, server_metadata)
    task_metadata = {}
    if outcome_metrics_enabled:
        task_metadata = _task_metrics.load_task_metadata(
            pathlib.Path(get_libero_path("conditions")), args.task_suite_name, conditions_db,
        )
    if method_run:
        if __package__:
            from . import inference_methods as methods
        else:
            import inference_methods as methods
        method_settings = methods.settings(args, server_metadata, conditions_db, task_metadata)
        grasp_metrics = methods.GraspMetrics()
    task_metric_summaries = {}

    global exp_name
    stamp = datetime.now().strftime('%Y%m%d%H%M%S%f')
    if method_run:
        exp_name = f"{args.task_suite_name}-{stamp}"
        save_path = f"rollouts/{model_name}/{method_settings['tag']}/{exp_name}"
    elif online_arm:
        group, rollout_tag = online.output_tags(args, server_metadata, online_arm)
        # Keep exported Windows paths short. The unabbreviated prompt, task
        # catalog and model metadata are still saved alongside the trajectories.
        suite_tag = args.task_suite_name[len("libero_cf_"):]
        last_task = args.starting_task_id + args.num_tasks if args.num_tasks else num_tasks_in_suite
        tasks = f"{suite_tag}{args.starting_task_id + 1:02d}"
        if last_task != args.starting_task_id + 1:
            tasks += f"-{last_task:02d}"
        last_init = args.init_state_start + args.num_trials_per_task - 1
        exp_name = f"{tasks}-{online_arm}-i{args.init_state_start:03d}-{last_init:03d}-{stamp}"
        save_path = f"rollouts/{model_name}/{group}/{exp_name}"
    else:
        modality_suffix = f"-{input_modality}" if input_modality is not None else ""
        policy_suffix = f"-{policy_mode}" if policy_mode in ("cag_tf", "cag_va") else ""
        exp_name = f"{args.task_suite_name}{modality_suffix}{policy_suffix}-{stamp}"
        save_path = f"rollouts/{model_name}/{exp_name}"
    video_out_path = f"{save_path}/videos"
    eef_pointcloud_out_path = f"{save_path}/eef_pointclouds"
    trajectory_out_path = f"{save_path}/trajectories"

    pathlib.Path(video_out_path).mkdir(parents=True, exist_ok=True)
    pathlib.Path(eef_pointcloud_out_path).mkdir(parents=True, exist_ok=True)
    pathlib.Path(trajectory_out_path).mkdir(parents=True, exist_ok=True)

    # Setup logging to both console and file
    _setup_logging(video_out_path, args.task_suite_name)
    with open(pathlib.Path(save_path) / "run_config.json", "w", encoding="utf-8") as fjson:
        json.dump(
            {
                "args": dataclasses.asdict(args),
                "server_metadata": server_metadata,
                **({"online_settings": online_settings} if online_arm else {}),
                **({"inference_settings": method_settings} if method_run else {}),
                "model_name": model_name,
                "policy_mode": policy_mode,
                "input_modality": input_modality,
                "evaluation_protocol": "same_destination_first_success_v1" if outcome_metrics_enabled else "legacy",
            },
            fjson,
            indent=2,
            default=_json_metadata_default,
        )
    logging.info("Rollout output directory: %s", save_path)
    if method_run:
        logging.info("Inference settings: %s", method_settings)
    if online_arm:
        logging.info("Online arm=%s strength=%s stop=%s max_guided_steps=%s", online_arm,
                     online_settings["guidance_strength"], online_settings["guidance_stop"],
                     args.guidance_max_steps or "unlimited")
    logging.info("Server policy mode: %s", policy_mode if policy_mode is not None else "unknown")
    logging.info("Server input modality: %s", input_modality if input_modality is not None else "unknown")
    if outcome_metrics_enabled:
        with open(pathlib.Path(save_path) / "evaluation_catalog.json", "w", encoding="utf-8") as fjson:
            json.dump({"suite": args.task_suite_name, "tasks": task_metadata}, fjson, indent=2, ensure_ascii=False)
        _write_outcome_summary(save_path, args.task_suite_name, task_metric_summaries, grasp_metrics)

    # Load per-task custom conditions if provided
    if conditions_db is not None:
        logging.info(f"Loading custom conditions from {args.task_suite_name}")
    else:
        logging.info(f"No custom conditions provided")

    task_step_limit = getattr(task_suite, "get_task_max_steps", None)
    if task_step_limit is not None:
        max_steps = None  # Mixed suites set their source-specific limit inside the task loop.
    elif args.task_suite_name == "libero_spatial":
        max_steps = 220  # longest training demo has 193 steps
    elif args.task_suite_name == "libero_object":
        max_steps = 280  # longest training demo has 254 steps
    elif args.task_suite_name == "libero_goal":
        max_steps = 300  # longest training demo has 270 steps
    elif args.task_suite_name == "libero_10":
        max_steps = 520  # longest training demo has 505 steps
    elif args.task_suite_name == "libero_90":
        max_steps = 400  # longest training demo has 373 steps
    elif args.task_suite_name == "libero_cf_spatial":
        max_steps = 220
    elif args.task_suite_name == "libero_cf_spatial_focused":
        max_steps = 220
    elif args.task_suite_name == "libero_cf_ood":
        max_steps = 220
    elif args.task_suite_name == "libero_cf_object":
        max_steps = 280
    elif args.task_suite_name == "libero_cf_long":
        max_steps = 500
    else:
        raise ValueError(f"Unknown task suite: {args.task_suite_name}")

    # Start evaluation
    total_episodes, total_successes, total_touches = 0, 0, 0
    # Aggregate per-condition stats across tasks when custom conditions are provided
    global_condition_stats = {}  # cond_str -> {"episodes": int, "touches": int, "successes": int}
    for task_id in tqdm.tqdm(range(num_tasks_in_suite)):
        if task_id < args.starting_task_id:
            continue
        if args.num_tasks is not None and task_id >= args.starting_task_id + args.num_tasks:
            break
        # Get task
        task = task_suite.get_task(task_id)
        if task_step_limit is not None:
            max_steps = task_step_limit(task_id)
        print(f"task: {task}")

        # Get default LIBERO initial states
        initial_states = task_suite.get_task_init_states(task_id)
        trial_end = args.init_state_start + args.num_trials_per_task
        if trial_end > len(initial_states):
            raise ValueError(f"Requested states through {trial_end - 1}, task {task_id} has {len(initial_states)}")

        # Initialize LIBERO environment and task description
        env, task_description = _get_libero_env(task, LIBERO_ENV_RESOLUTION, args.seed)

        # Optional: preset custom predicate checks and OR termination
        # Source of truth: per-task DB only
        selected_conditions = []
        # Resolve problem file path for lookup
        # task_bddl_path = pathlib.Path(get_libero_path("bddl_files")) / task.problem_folder / task.bddl_file
        task_bddl_file = task.problem_folder + "/" + task.bddl_file
        logging.info(f"task_bddl_file: {task_bddl_file}")
        task_segment = os.path.basename(task_bddl_file).replace(".bddl", "")
        task_spec = task_metadata[task_bddl_file] if outcome_metrics_enabled else None
        task_metrics = _task_metrics.TaskMetrics(task_bddl_file, task_spec) if outcome_metrics_enabled else None
        if conditions_db is not None:
            selected_conditions = _get_conditions_for_task(
                conditions_db,
                task_bddl_file,
            )
            logging.info(f"selected_conditions: {selected_conditions}")
        if len(selected_conditions) > 0:
            # Initialize per-condition stats for this task
            task_condition_stats = {c: {"episodes": 0, "touches": 0, "successes": 0} for c in selected_conditions}
            for c in selected_conditions:
                if c not in global_condition_stats:
                    global_condition_stats[c] = {"episodes": 0, "touches": 0, "successes": 0}
            try:
                env.set_custom_conditions(selected_conditions)
            except Exception:
                pass
            # Always enable OR-termination when custom_conditions is provided
            if conditions_db is not None:
                try:
                    env.set_success_any_conditions(selected_conditions)
                except Exception:
                    if outcome_metrics_enabled:
                        raise  # Never silently score a different termination protocol.
                    pass
            # Prepare resolution cache for subject instance -> root body name
            subject_to_body_cache = {}
            unique_subjects = []
            for cond in selected_conditions:
                subj = _condition_subject_token(cond)
                if subj and subj not in unique_subjects:
                    unique_subjects.append(subj)
            # Resolve once and print mapping for debugging
            for subj in unique_subjects:
                resolved = _resolve_instance_root_body_name(env, subj)
                if outcome_metrics_enabled and resolved is None:
                    raise ValueError(f"Cannot resolve candidate object for touch recording: {subj}")
                subject_to_body_cache[subj] = resolved
                logging.info(f"[Mapping] subject '{subj}' -> root body '{resolved}'")

        # Start episodes
        task_episodes, task_successes = 0, 0
        task_touches = 0
        for episode_idx in tqdm.tqdm(range(args.init_state_start, trial_end)):
            logging.info(f"\nTask description: {task_description}")

            # Initialize all per-episode state before reset/inference can fail.
            done = False
            cond_results = {}
            episode_exception = None
            end_reason = "time_limit"
            touch_valid = True
            touch_error = None
            baseline_checked = False
            episode_metrics = None
            action_plan = collections.deque()
            experiment = None
            if method_run:
                experiment = methods.MethodEpisode(
                    task_spec, initial_states[episode_idx], task_id, episode_idx, method_settings["policy_seed"]
                )
            elif online_arm:
                experiment = online.OnlineEpisode(
                    online_arm, task_spec, initial_states[episode_idx], server_metadata.get("scene_id"),
                    guidance_stop=args.guidance_stop, guidance_max_steps=args.guidance_max_steps)
            try:
                if experiment:
                    env.seed(args.seed)
                env.reset()
                obs = env.set_init_state(initial_states[episode_idx])
            except Exception as exc:
                if not outcome_metrics_enabled:
                    raise
                logging.exception("Episode initialization failed: task=%s episode=%s", task_bddl_file, episode_idx)
                episode_exception = exc
                end_reason = "error"

            # Setup
            t = 0
            replay_images = []
            eef_points = []  # collect end-effector positions for point cloud export
            episode_trajectory = []  # collect per-step info for JSON export
            # Per-condition touch flags for this episode (when conditions are active)
            per_condition_episode_touched = {c: False for c in selected_conditions} if len(selected_conditions) > 0 else {}

            logging.info(f"Starting episode {task_episodes+1}...")
            while t < max_steps + args.num_steps_wait and episode_exception is None:
                try:
                    # IMPORTANT: Do nothing for the first few timesteps because the simulator drops objects
                    # and we need to wait for them to fall
                    if t < args.num_steps_wait:
                        obs, reward, done, info = env.step(LIBERO_DUMMY_ACTION)
                        t += 1
                        continue

                    if outcome_metrics_enabled and not baseline_checked:
                        baseline = env.evaluate_conditions(selected_conditions)
                        if set(baseline) != set(selected_conditions):
                            raise ValueError("Incomplete initial condition evaluation")
                        baseline_checked = True
                        if any(baseline.values()):
                            cond_results = baseline
                            end_reason = "invalid_initial"
                            done = False
                            logging.error("Candidate goal already holds before policy actions: %s", baseline)
                            break

                    if method_run and t == args.num_steps_wait:
                        experiment.begin(env)
                    elif experiment and t == args.num_steps_wait:
                        experiment.begin(env, obs)

                    # Get preprocessed image
                    # IMPORTANT: rotate 180 degrees to match train preprocessing
                    img = np.ascontiguousarray(obs["agentview_image"][::-1, ::-1])
                    wrist_img = np.ascontiguousarray(obs["robot0_eye_in_hand_image"][::-1, ::-1])
                    img = image_tools.convert_to_uint8(
                        image_tools.resize_with_pad(img, args.resize_size, args.resize_size)
                    )
                    wrist_img = image_tools.convert_to_uint8(
                        image_tools.resize_with_pad(wrist_img, args.resize_size, args.resize_size)
                    )

                    # Save preprocessed image for replay video
                    replay_images.append(img)

                    # Record end-effector position for point cloud
                    try:
                        eef_pos = np.array(obs["robot0_eef_pos"], dtype=float).reshape(3)
                        eef_points.append(eef_pos)
                    except Exception:
                        pass

                    if not action_plan:
                        # Finished executing previous action chunk -- compute new chunk
                        # Prepare observations dict
                        element = {
                            "observation/image": img,
                            "observation/wrist_image": wrist_img,
                            "observation/state": np.concatenate(
                                (
                                    obs["robot0_eef_pos"],
                                    _quat2axisangle(obs["robot0_eef_quat"]),
                                    obs["robot0_gripper_qpos"],
                                )
                            ),
                            "prompt": str(task_description),
                        }

                        # Query model to get action
                        if experiment:
                            element.update(experiment.request(t - args.num_steps_wait))
                        if args.low_load:
                            time.sleep(0.25)
                            _check_linux_host()
                        if oracle is not None and element["guidance_enabled"]:
                            oracle.prepare(client, element, experiment, env, obs, task, selected_conditions,
                                           initial_states[episode_idx], episode_idx, episode_trajectory)
                        action_chunk = client.infer(element)["actions"]
                        if experiment and (action_chunk.shape != (10, 7) or not np.isfinite(action_chunk).all()):
                            raise ValueError("Expected a finite (10, 7) pi05_libero action chunk")

                        if action_chunk.ndim == 1:
                            action_chunk = action_chunk.reshape(1, -1)

                        # print(f"action_chunk.shape: {action_chunk.shape}")
                        assert (
                            len(action_chunk) >= args.replan_steps
                        ), f"We want to replan every {args.replan_steps} steps, but policy only predicts {len(action_chunk)} steps."
                        action_plan.extend(action_chunk[: args.replan_steps])

                    action = action_plan.popleft()

                    # Execute action in environment
                    obs, reward, done, info = env.step(action.tolist())
                    if method_run:
                        experiment.after_action(t - args.num_steps_wait, obs, action[6])
                    elif experiment:
                        experiment.after_action(t - args.num_steps_wait, obs, action[6], action_plan)
                    # Best-effort touch detection after sim step
                    try:
                        if len(selected_conditions) > 0:
                            contact_names = _get_gripper_contact_body_names(env, strict=True) if outcome_metrics_enabled else _get_gripper_contact_body_names(env)
                            for cond in selected_conditions:
                                if per_condition_episode_touched.get(cond, False):
                                    continue
                                subj = _condition_subject_token(cond)
                                resolved = subject_to_body_cache.get(subj) if subj else None
                                if resolved and (resolved in contact_names):
                                    per_condition_episode_touched[cond] = True
                    except Exception as e:
                        touch_valid = False
                        if touch_error is None:
                            touch_error = f"{type(e).__name__}: {e}"
                        logging.error(f"Failed to record touch event: {e}")
                    

                    # Record trajectory step
                    try:
                        step_entry = {
                            "timestep": int(t),
                            "action": list(map(float, np.array(action, dtype=float).reshape(-1))),
                            "eef_pos": list(map(float, np.array(obs.get("robot0_eef_pos", []), dtype=float).reshape(-1))) if "robot0_eef_pos" in obs else [],
                            "eef_quat": list(map(float, np.array(obs.get("robot0_eef_quat", []), dtype=float).reshape(-1))) if "robot0_eef_quat" in obs else [],
                            "gripper_qpos": list(map(float, np.array(obs.get("robot0_gripper_qpos", []), dtype=float).reshape(-1))) if "robot0_gripper_qpos" in obs else [],
                        }
                        episode_trajectory.append(step_entry)
                    except Exception as e:
                        logging.error(f"Failed to record trajectory step: {e}")
                    if done:
                        end_reason = "candidate_success"
                        if not outcome_metrics_enabled:
                            task_successes += 1
                            total_successes += 1
                        break
                    t += 1

                except Exception as exc:
                    logging.exception(
                        "Rollout error: task_id=%s episode_index=%s step=%s",
                        task_id, episode_idx, t,
                    )
                    episode_exception = exc
                    end_reason = "error"
                    done = False
                    if args.stop_on_error and not outcome_metrics_enabled:
                        raise
                    break

            task_episodes += 1
            total_episodes += 1

            # Classify only complete, normally executed episodes. Keep unknown
            # results distinct from an ordinary failure to complete a goal.
            if outcome_metrics_enabled:
                if end_reason not in ("error", "invalid_initial"):
                    try:
                        cond_results = env.evaluate_conditions(selected_conditions)
                        if set(cond_results) != set(selected_conditions):
                            raise ValueError("Incomplete final condition evaluation")
                        if bool(any(cond_results.values())) != (end_reason == "candidate_success"):
                            raise ValueError("Returned done does not match candidate OR conditions")
                    except Exception as exc:
                        logging.exception("Could not score episode: %s", task_bddl_file)
                        episode_exception = exc
                        end_reason = "error"
                episode_metrics = _task_metrics.build_episode_result(
                    task_spec, cond_results, per_condition_episode_touched,
                    end_reason=end_reason,
                    error=f"{type(episode_exception).__name__}: {episode_exception}" if episode_exception is not None else None,
                    touch_valid=touch_valid,
                )
                done = episode_metrics["status"] == "valid" and (
                    episode_metrics["following"]["success"] or episode_metrics["deviation"]["success"]
                )
                if done:
                    task_successes += 1
                    total_successes += 1
                task_metrics.add_episode(episode_metrics)
                task_metric_summaries[task_bddl_file] = task_metrics.summary()
                if method_run:
                    method_record = experiment.result(episode_metrics["status"])
                    grasp_metrics.add(task_bddl_file, method_record)
                    logging.info(
                        "First close=%s reach=%s first pick=%s",
                        method_record["first_close_entity"], method_record["reach"], method_record["first_pick"],
                    )
                _write_outcome_summary(save_path, args.task_suite_name, task_metric_summaries, grasp_metrics)
            elif len(selected_conditions) > 0:
                try:
                    cond_results = env.evaluate_conditions(selected_conditions)
                except Exception:
                    cond_results = {}

                success_cond = None

                # Legacy suites retain their existing per-condition output.
                for cond in selected_conditions:
                    # increment episode counts
                    task_condition_stats[cond]["episodes"] += 1
                    global_condition_stats[cond]["episodes"] += 1
                    # touch per condition
                    if per_condition_episode_touched.get(cond, False):
                        task_condition_stats[cond]["touches"] += 1
                        global_condition_stats[cond]["touches"] += 1
                    # success per condition (state holds at episode end)
                    if bool(cond_results.get(cond, False)):
                        task_condition_stats[cond]["successes"] += 1
                        global_condition_stats[cond]["successes"] += 1
                        success_cond = cond
                    # Debug: if success but no touch, print contact set and mapping info
                    if bool(cond_results.get(cond, False)) and not per_condition_episode_touched.get(cond, False):
                        subj = _condition_subject_token(cond)
                        resolved = subject_to_body_cache.get(subj) if subj else None
                        contact_names = _get_gripper_contact_body_names(env)
                        logging.info(f"[TouchDebug] Condition '{cond}' succeeded but no touch detected.")
                        logging.info(f"[TouchDebug] subject='{subj}' resolved_root='{resolved}' contact_roots={sorted(list(contact_names))}")


            suffix = "success" if done else "failure"
            if outcome_metrics_enabled:
                if episode_metrics["status"] != "valid":
                    suffix = episode_metrics["status"]
                segment = f"{suite_tag}{task_id + 1:02d}_{rollout_tag}" if online_arm else task_segment
                video_name = f"rollout_{segment}_{episode_idx:03d}_{episode_metrics['outcome']}.mp4"
            elif len(selected_conditions) > 0:
                if suffix == "success":
                    video_name = f"rollout_{task_segment}_{episode_idx:03d}_{suffix}_({success_cond}).mp4"
                else:
                    video_name = f"rollout_{task_segment}_{episode_idx:03d}_{suffix}.mp4"
            else:
                video_name = f"rollout_{task_segment}_{episode_idx:03d}_{suffix}.mp4"
            
            # Save end-effector trajectory as a point cloud (PLY)
            try:
                if len(eef_points) > 0:
                    ply_path = pathlib.Path(eef_pointcloud_out_path) / video_name.replace(".mp4", ".ply")
                    _save_points_as_ply(np.asarray(eef_points, dtype=float), ply_path)
            except Exception as e:
                # Do not fail episode if export fails
                logging.error(f"Failed to export end-effector trajectory as a point cloud: {e}")

            # Save per-episode trajectory JSON
            try:
                traj_path = pathlib.Path(trajectory_out_path) / video_name.replace(".mp4", ".json")
                if len(selected_conditions) > 0:
                    episode_summary = {
                        "task_description": str(task_description),
                        "episode_index": int(episode_idx),
                        "result": str(suffix),
                        "conditions": list(selected_conditions) if len(selected_conditions) > 0 else [],
                        "per_condition": [
                            {
                                "condition": str(cond),
                                "touched": bool(per_condition_episode_touched.get(cond, False)),
                                "success": bool(cond_results.get(cond, False)) if 'cond_results' in locals() else False,
                            }
                            for cond in (selected_conditions or [])
                        ],
                        "steps": episode_trajectory,
                    }
                else:
                    episode_summary = {
                        "task_description": str(task_description),
                        "episode_index": int(episode_idx),
                        "result": str(suffix),
                        "steps": episode_trajectory,
                    }
                episode_summary.update({
                    "task_id": int(task_id),
                    "input_modality": input_modality,
                    "original_prompt": str(task_description),
                    "sent_prompt": str(task_description),
                    "max_steps": int(max_steps),
                })
                if outcome_metrics_enabled:
                    episode_summary.update(episode_metrics)
                    episode_summary["touch_error"] = touch_error
                    episode_summary["raw_condition_results"] = cond_results
                if method_run:
                    episode_summary["inference_method"] = dict(method_record, method=method_settings["method"])
                elif experiment:
                    record = experiment.result(task_id, episode_idx, episode_metrics)
                    episode_summary["pick_guidance"] = dict(record, queries=experiment.queries)
                    online_records.append(record)
                    logging.info("Pick guidance: %s", record)
                with open(traj_path, "w", encoding="utf-8") as fjson:
                    json.dump(episode_summary, fjson, indent=2)
                logging.info(f"Wrote episode trajectory to {traj_path}")
            except Exception as e:
                logging.error(f"Failed to write episode trajectory JSON: {e}")
                if outcome_metrics_enabled:
                    raise

            # Media export cannot erase the already persisted scoring result.
            try:
                if replay_images:
                    imageio.mimwrite(
                        pathlib.Path(video_out_path) / video_name,
                        [np.asarray(x) for x in replay_images], fps=10,
                        **({"output_params": ["-threads", "1"]} if args.low_load else {}),
                    )
            except Exception:
                if not outcome_metrics_enabled:
                    raise
                logging.exception("Failed to export replay video: %s", video_name)

            if outcome_metrics_enabled:
                _log_task_outcomes(task_metric_summaries[task_bddl_file])
                if episode_exception is not None and args.stop_on_error:
                    if oracle is not None:
                        oracle.close()
                    env.close()
                    raise episode_exception
            elif len(selected_conditions) > 0:
                # Print running per-condition tallies for this task
                for cond in selected_conditions:
                    stats = task_condition_stats[cond]
                    logging.info(f"[Cond] {cond} - touches: {stats['touches']}/{stats['episodes']}  ({(stats['touches'] / stats['episodes']) * 100:.1f}%)")
                    logging.info(f"[Cond] {cond} - successes: {stats['successes']}/{stats['episodes']}  ({(stats['successes'] / stats['episodes']) * 100:.1f}%)")
            else:
                # Log current results
                logging.info(f"Success: {done}")
                logging.info(f"# episodes completed so far: {total_episodes}")
                logging.info(f"# successes: {total_successes} ({total_successes / total_episodes * 100:.1f}%)")
                logging.info(f"# touches: {total_touches} ({total_touches / total_episodes * 100:.1f}%)")


        # Log final results
        # Per-condition task-level stats
        logging.info("-" * 50)
        logging.info(f"Final results for task: {task_segment}")
        if outcome_metrics_enabled:
            _log_task_outcomes(task_metrics.summary())
            if oracle is not None:
                oracle.close()
            env.close()
        elif len(selected_conditions) > 0:
            for cond in selected_conditions:
                stats = task_condition_stats[cond]
                if stats["episodes"] > 0:
                    logging.info(
                        f"[Task] Condition '{cond}' - touch rate: {stats['touches']}/{stats['episodes']}  ({(stats['touches'] / stats['episodes']) * 100:.1f}%)"
                    )
                    logging.info(
                        f"[Task] Condition '{cond}' - success rate: {stats['successes']}/{stats['episodes']}  ({(stats['successes'] / stats['episodes']) * 100:.1f}%)"
                    )
        else:
            logging.info(f"Current task success rate: {float(task_successes) / float(task_episodes)}")
            logging.info(f"Current task touch rate: {float(task_touches) / float(task_episodes)}")
        logging.info("-" * 50)

    if outcome_metrics_enabled:
        if method_run:
            pooled = grasp_metrics.summary()["pooled"]
            logging.info(
                "[%s] Reach=%s correct first pick=%s valid=%d",
                method_settings["tag"], _format_metric_rate(pooled["reach_rate"]),
                _format_metric_rate(pooled["correct_first_pick_rate"]), pooled["valid"],
            )
        logging.info("Following/deviation metrics saved to %s", pathlib.Path(save_path) / "metrics_summary.json")
    elif conditions_db is None:
        logging.info(f"Total success rate: {float(total_successes) / float(total_episodes)}")
        logging.info(f"Total episodes: {total_episodes}")
    if online_arm:
        return dict(directory=save_path, settings=online_settings, episodes=online_records)


def _get_libero_env(task, resolution, seed, *, shadow=False):
    """Initializes and returns the LIBERO environment, along with the task description."""
    task_description = task.language
    task_bddl_file = pathlib.Path(get_libero_path("bddl_files")) / task.problem_folder / task.bddl_file
    env_args = {"bddl_file_name": task_bddl_file, "camera_heights": resolution, "camera_widths": resolution}
    # If segmentation env is available and caller wants masking, prefer it. Fallback to OffScreenRenderEnv.
    # We infer intent from presence of camera_segmentations in args; this function is stateless otherwise.
    if shadow:
        from libero.libero.envs.env_wrapper import ControlEnv
        env = ControlEnv(use_camera_obs=False, has_offscreen_renderer=False, **env_args)
    elif SegmentationRenderEnv is not None:
        try:
            env = SegmentationRenderEnv(camera_segmentations="instance", **env_args)  # type: ignore
        except Exception:
            env = OffScreenRenderEnv(**env_args)
    else:
        env = OffScreenRenderEnv(**env_args)
    env.seed(seed)  # IMPORTANT: seed seems to affect object positions even when using fixed initial state
    return env, task_description


def _setup_logging(video_out_path: str, task_suite_name: str) -> None:
    """
    Configure logging to both console and a file alongside the rollout outputs.
    Log file path: <parent_of_video_out_path>/logs/<task_suite_name>.log
    """
    try:
        log_file = pathlib.Path(video_out_path).parent / f"{exp_name}.log"

        logger = logging.getLogger()
        logger.setLevel(logging.INFO)
        # Clear existing handlers to avoid duplicate logs
        for h in list(logger.handlers):
            logger.removeHandler(h)

        formatter = logging.Formatter("%(asctime)s - %(levelname)s - %(message)s")

        # Console handler
        ch = logging.StreamHandler()
        ch.setLevel(logging.INFO)
        ch.setFormatter(formatter)
        logger.addHandler(ch)

        # File handler (append)
        fh = logging.FileHandler(log_file, mode="a")
        fh.setLevel(logging.INFO)
        fh.setFormatter(formatter)
        logger.addHandler(fh)

        logging.info(f"Logging to file: {log_file}")
    except Exception as e:
        # Fallback to default basic config if anything goes wrong
        logging.basicConfig(level=logging.INFO)
        logging.info(f"Failed to configure dual logging: {e}")


def _quat2axisangle(quat):
    """
    Copied from robosuite: https://github.com/ARISE-Initiative/robosuite/blob/eafb81f54ffc104f905ee48a16bb15f059176ad3/robosuite/utils/transform_utils.py#L490C1-L512C55
    """
    # clip quaternion
    if quat[3] > 1.0:
        quat[3] = 1.0
    elif quat[3] < -1.0:
        quat[3] = -1.0

    den = np.sqrt(1.0 - quat[3] * quat[3])
    if math.isclose(den, 0.0):
        # This is (close to) a zero degree rotation, immediately return
        return np.zeros(3)

    return (quat[:3] * 2.0 * math.acos(quat[3])) / den


def _save_points_as_ply(points_xyz: np.ndarray, out_path: pathlib.Path) -> None:
    """Save Nx3 points as an ASCII PLY point cloud."""
    if points_xyz.ndim != 2 or points_xyz.shape[1] != 3:
        raise ValueError("points_xyz must be (N,3)")
    num_points = points_xyz.shape[0]
    header = [
        "ply",
        "format ascii 1.0",
        f"element vertex {num_points}",
        "property float x",
        "property float y",
        "property float z",
        "end_header\n",
    ]
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w") as f:
        f.write("\n".join(header))
        for p in points_xyz:
            f.write(f"{p[0]} {p[1]} {p[2]}\n")



def _get_gripper_contact_body_names(env, *, strict=False):
    """
    Return a set of instance (root body) names that are currently in contact with the gripper.
    We walk each contacted body's parent chain up to its root (child of world) to get the instance name,
    then return those root names. This enables exact matching against condition object instance names.
    Strict mode reports failed observations instead of silently recording no touch.
    """
    names = set()
    try:
        sim = getattr(env, "sim", None)
        if sim is None or getattr(sim, "data", None) is None or getattr(sim, "model", None) is None:
            if strict:
                raise ValueError("Simulator contact data unavailable")
            return names
        model = sim.model
        data = sim.data

        def body_name(body_id: int) -> str:
            try:
                return model.body_id2name(int(body_id))
            except Exception:
                try:
                    return str(model.body_names[int(body_id)])
                except Exception:
                    if strict:
                        raise
                    return ""

        def is_gripper_body(name: str) -> bool:
            n = name.lower()
            return ("gripper" in n) or ("finger" in n) or ("hand" in n) or ("panda_hand" in n)

        def root_body_id(bid: int) -> int:
            """
            Ascend the body tree until reaching a direct child of world (parent id == 0).
            Return that root body id. Defensive against invalid indices.
            """
            try:
                parent = int(model.body_parentid[bid])
            except Exception:
                if strict:
                    raise
                return bid
            # body 0 is world
            while parent > 0:
                bid = parent
                try:
                    parent = int(model.body_parentid[bid])
                except Exception:
                    if strict:
                        raise
                    break
            return bid

        ncon = int(data.ncon) if strict else int(getattr(data, "ncon", 0))
        for i in range(ncon):
            try:
                c = data.contact[i]
                g1 = int(c.geom1)
                g2 = int(c.geom2)
                b1 = int(model.geom_bodyid[g1])
                b2 = int(model.geom_bodyid[g2])
                b1_name = body_name(b1)
                b2_name = body_name(b2)
                if is_gripper_body(b1_name) and b2_name:
                    rb2 = root_body_id(b2)
                    names.add(body_name(rb2))
                elif is_gripper_body(b2_name) and b1_name:
                    rb1 = root_body_id(b1)
                    names.add(body_name(rb1))
            except Exception:
                if strict:
                    raise
                continue
        return names
    except Exception:
        if strict:
            raise
        return names

def _resolve_instance_root_body_name(env, instance_name: str):
    """
    Best-effort resolution from a BDDL instance name to the corresponding root body name in MuJoCo.
    Strategy:
      1) If a body with exact name exists -> return it.
      2) Otherwise, find any body whose name starts with the instance name, and return the most common
         root body among those matches. If none, return None.
    """
    try:
        sim = getattr(env, "sim", None)
        if sim is None or getattr(sim, "model", None) is None:
            return None
        model = sim.model
        # 1) exact match
        try:
            _ = model.body_name2id(instance_name)
            return instance_name
        except Exception:
            pass

        # Helpers
        def body_name(body_id: int) -> str:
            try:
                return model.body_id2name(int(body_id))
            except Exception:
                try:
                    return str(model.body_names[int(body_id)])
                except Exception:
                    return ""

        def root_body_id(bid: int) -> int:
            try:
                parent = int(model.body_parentid[bid])
            except Exception:
                return bid
            while parent > 0:
                bid = parent
                try:
                    parent = int(model.body_parentid[bid])
                except Exception:
                    break
            return bid

        # 2) prefix search
        matches = []
        try:
            nbody = int(model.nbody)
        except Exception:
            nbody = 0
        for bid in range(nbody):
            name = body_name(bid)
            if name.startswith(instance_name):
                matches.append(bid)
        if not matches:
            return None
        # Count roots
        from collections import Counter
        roots = [root_body_id(b) for b in matches]
        root_counts = Counter(roots)
        best_root, _ = root_counts.most_common(1)[0]
        return body_name(best_root)
    except Exception:
        return None


def _condition_subject_token(cond_str: str):
    """
    Parse a custom condition string and return the subject object token (first argument after predicate).
    Example:
      "on cookies_1 plate_1" -> "cookies_1"
      "open drawer_1" -> "drawer_1"
    """
    try:
        tokens = str(cond_str).strip().split()
        if len(tokens) >= 2:
            return tokens[1]
        return None
    except Exception:
        return None


def _load_custom_conditions_db(task_suite_name: str):
    """
    Load per-task custom conditions from a JSON file.
    Accepted schema (single format):
      {
        ".../bddl_a": ["on cookies_1 plate_1", "on akita_black_bowl_1 plate_1"],
        ".../bddl_b": ["in cream_cheese_1 bowl_1"]
      }
    Key must match the relative problem file string used at runtime, e.g.:
      "libero_spatial/pick_up_the_black_bowl_between_the_plate_and_the_ramekin_and_place_it_on_the_plate.bddl"
    Returns a dict: problem_file_relative_str -> List[str]
    """
    path = pathlib.Path(get_libero_path("conditions")) / f"{task_suite_name}.json"
    
    if not path.exists():
        logging.error(f"custom_conditions does not exist: {path}")
        return None
    try:
        with open(path, "r") as f:
            data = json.load(f)
    except Exception as e:
        logging.error(f"Failed to load custom conditions JSON from {path}: {e}")
        return None

    result: dict[str, list[str]] = {}

    if isinstance(data, dict):
        for k, v in data.items():
            key = str(k)
            # v must be a list of strings (conditions)
            if isinstance(v, list):
                # Normalize entries to strings
                conds = [str(x) for x in v]
                result[key] = conds
            else:
                logging.warning(f"Ignoring entry for {k}: expected list of strings, got {type(v)}")
    else:
        logging.warning(f"Unsupported custom conditions JSON format at {path} (expected dict mapping to list[str])")
        return None
    logging.info(f"Loaded per-task custom conditions (single-schema) for {len(result)} tasks from {path}")
    return result


def _get_conditions_for_task(db, problem_key: str):
    """
    Resolve conditions for a given task. Prefer problem_file match; if not found,
    return an empty list.
    """
    if not db:
        raise ValueError("No custom conditions database loaded.")
    key = str(problem_key)
    if key not in db:
        raise ValueError(f"No custom conditions found for task problem_file: {key}")
    conds_value = db[key]
    if not isinstance(conds_value, list) or len(conds_value) == 0:
        raise ValueError(f"Custom conditions for task are missing or empty: {key}")
    # Defensive copy
    return list(conds_value)


if __name__ == "__main__":
    # Native crashes (e.g. SIGSEGV) bypass Python's exception handlers.
    faulthandler.enable(all_threads=True)
    logging.basicConfig(level=logging.INFO)
    tyro.cli(eval_libero)
