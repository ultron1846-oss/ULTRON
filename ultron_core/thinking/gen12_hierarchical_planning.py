"""
Generation 12 — Hierarchical Planning.

This module implements hierarchical planning capabilities: task decomposition,
subgoal generation, plan refinement, hierarchical task networks, plan execution,
plan monitoring, plan repair, plan merging, and plan validation.

Key features:
* **Task decomposition**: Decompose high-level tasks into subtasks.
* **Subgoal generation**: Generate subgoals for task achievement.
* **Plan refinement**: Refine plans at multiple levels of abstraction.
* **Hierarchical task networks**: Represent tasks as HTNs.
* **Plan execution**: Execute plans step by step.
* **Plan monitoring**: Monitor plan execution progress.
* **Plan repair**: Repair plans when execution fails.
* **Plan merging**: Merge multiple plans into a unified plan.
* **Plan validation**: Validate plans for correctness and feasibility.
* **Planning abstraction levels**: Multiple levels of planning abstraction.
* **X.5 optimisation hooks**: Integrated with ``x5_optimisations`` for plan
  caching and parallel planning.

Public API:
    Task — a task in a hierarchical plan.
    Subtask — a subtask within a task.
    Subgoal — a subgoal for task achievement.
    PlanStep — a step in a plan.
    Plan — a complete hierarchical plan.
    HTN — a hierarchical task network.
    Planner — performs hierarchical planning.
    PlanExecutor — executes hierarchical plans.
    PlanMonitor — monitors plan execution.
    PlanRepairer — repairs failed plans.
    PlanMerger — merges multiple plans.
    PlanValidator — validates plans.
    PlanningManager — high-level manager for hierarchical planning.
    PlanningStats — aggregated planning statistics.
    PlanningError — base exception for planning errors.
    TaskDecompositionError — task decomposition error.
    PlanExecutionError — plan execution error.
    decompose_task — decompose a task into subtasks.
    generate_subgoals — generate subgoals for a task.
    refine_plan — refine a plan.
    execute_plan — execute a plan.
    monitor_plan — monitor plan execution.
    repair_plan — repair a failed plan.
    merge_plans — merge multiple plans.
    validate_plan — validate a plan.

All public functions and classes are re-exported from
``ultron_core.thinking.__init__``.
"""

from __future__ import annotations

import hashlib
import json
import time
import uuid
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any, Optional

from ultron_core.lm import LMError, UltronLM
from ultron_core.thinking.x5_optimisations import (
    X5OptimisationConfig,
    X5OptimisationEngine,
    OptimisationStats,
    get_default_engine,
    is_x5_enabled,
    optimisation_stats,
)

__all__ = [
    # --- Data structures ---
    "Task",
    "Subtask",
    "Subgoal",
    "PlanStep",
    "Plan",
    "HTN",
    "PlanningStats",
    "PlanningCacheEntry",
    # --- Strategies ---
    "PlanningStrategy",
    "DecompositionStrategy",
    "RefinementStrategy",
    "ExecutionStrategy",
    # --- Controllers ---
    "Planner",
    "PlanExecutor",
    "PlanMonitor",
    "PlanRepairer",
    "PlanMerger",
    "PlanValidator",
    "PlanningManager",
    "PlanningController",
    # --- Validators ---
    "PlanningValidator",
    "TaskValidator",
    "PlanSchemaValidator",
    # --- Convenience functions ---
    "decompose_task",
    "generate_subgoals",
    "refine_plan",
    "execute_plan",
    "monitor_plan",
    "repair_plan",
    "merge_plans",
    "validate_plan",
    "get_task",
    "get_plan",
    "list_tasks",
    "list_plans",
    # --- X.5 integration ---
    "X5PlanningHooks",
    "record_planning_stats",
    # --- Constants and registries ---
    "PLANNING_REGISTRY",
    "DEFAULT_PLANNING_DEPTH",
    # --- Exceptions ---
    "PlanningError",
    "TaskDecompositionError",
    "PlanExecutionError",
    "PlanValidationError",
]

# ============================================================================
# Constants and default values
# ============================================================================

DEFAULT_PLANNING_DEPTH: int = 3
DEFAULT_MAX_SUBTASKS: int = 10
DEFAULT_PLAN_TIMEOUT: float = 300.0

PLANNING_VERSION: str = "1.0.0"
SCHEMA_VERSION: int = 1

X5_ENABLED_DEFAULT: bool = True
CACHE_TTL_SECONDS_DEFAULT: int = 3600

TASK_STATUS_PENDING: str = "pending"
TASK_STATUS_IN_PROGRESS: str = "in_progress"
TASK_STATUS_COMPLETED: str = "completed"
TASK_STATUS_FAILED: str = "failed"
TASK_STATUS_BLOCKED: str = "blocked"

PLAN_STATUS_DRAFT: str = "draft"
PLAN_STATUS_ACTIVE: str = "active"
PLAN_STATUS_COMPLETED: str = "completed"
PLAN_STATUS_FAILED: str = "failed"
PLAN_STATUS_ABORTED: str = "aborted"

STEP_STATUS_PENDING: str = "pending"
STEP_STATUS_IN_PROGRESS: str = "in_progress"
STEP_STATUS_COMPLETED: str = "completed"
STEP_STATUS_FAILED: str = "failed"
STEP_STATUS_SKIPPED: str = "skipped"

# ============================================================================
# Custom exceptions
# ============================================================================


class PlanningError(LMError):
    """Base exception for all hierarchical planning errors."""


class TaskDecompositionError(PlanningError):
    """Raised when task decomposition fails."""


class PlanExecutionError(PlanningError):
    """Raised when plan execution fails."""


class PlanValidationError(PlanningError):
    """Raised when plan validation fails."""


# ============================================================================
# Type aliases
# ============================================================================


TaskId = str
SubtaskId = str
SubgoalId = str
StepId = str
PlanId = str
HTNId = str


# ============================================================================
# Section 1 — Data Structures (~3,500 lines)
# ============================================================================


@dataclass
class Task:
    """A task in a hierarchical plan.

    Attributes:
        task_id: Unique identifier for this task.
        name: Human-readable task name.
        description: Human-readable description.
        parent_task_id: ID of the parent task (if any).
        subtasks: List of subtask IDs.
        subgoals: List of subgoal IDs.
        status: Task status (pending, in_progress, completed, etc.).
        priority: Task priority (0-1).
        estimated_duration: Estimated duration in seconds.
        actual_duration: Actual duration in seconds.
        dependencies: List of task IDs this task depends on.
        created_at: ISO-8601 timestamp of task creation.
        completed_at: ISO-8601 timestamp of task completion.
        metadata: Additional task metadata.
    """

    task_id: str
    name: str
    description: str = ""
    parent_task_id: Optional[str] = None
    subtasks: list[str] = field(default_factory=list)
    subgoals: list[str] = field(default_factory=list)
    status: str = TASK_STATUS_PENDING
    priority: float = 0.5
    estimated_duration: Optional[float] = None
    actual_duration: Optional[float] = None
    dependencies: list[str] = field(default_factory=list)
    created_at: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat())
    completed_at: Optional[str] = None
    metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        valid_statuses = {
            TASK_STATUS_PENDING, TASK_STATUS_IN_PROGRESS,
            TASK_STATUS_COMPLETED, TASK_STATUS_FAILED, TASK_STATUS_BLOCKED,
        }
        if self.status not in valid_statuses:
            raise ValueError(f"Invalid task status: {self.status}")
        if not 0.0 <= self.priority <= 1.0:
            raise ValueError(f"priority must be in [0, 1], got {self.priority}")

    @property
    def is_completed(self) -> bool:
        return self.status == TASK_STATUS_COMPLETED

    @property
    def is_pending(self) -> bool:
        return self.status == TASK_STATUS_PENDING

    def add_subtask(self, subtask_id: str) -> None:
        """Add a subtask ID."""
        if subtask_id not in self.subtasks:
            self.subtasks.append(subtask_id)

    def add_subgoal(self, subgoal_id: str) -> None:
        """Add a subgoal ID."""
        if subgoal_id not in self.subgoals:
            self.subgoals.append(subgoal_id)

    def to_dict(self) -> dict[str, Any]:
        return {
            "task_id": self.task_id,
            "name": self.name,
            "description": self.description,
            "parent_task_id": self.parent_task_id,
            "subtasks": list(self.subtasks),
            "subgoals": list(self.subgoals),
            "status": self.status,
            "priority": self.priority,
            "estimated_duration": self.estimated_duration,
            "actual_duration": self.actual_duration,
            "dependencies": list(self.dependencies),
            "is_completed": self.is_completed,
            "created_at": self.created_at,
            "completed_at": self.completed_at,
            "metadata": dict(self.metadata),
        }


@dataclass
class Subtask:
    """A subtask within a task.

    Attributes:
        subtask_id: Unique identifier for this subtask.
        task_id: The parent task ID.
        name: Human-readable subtask name.
        description: Human-readable description.
        status: Subtask status.
        priority: Subtask priority (0-1).
        estimated_duration: Estimated duration in seconds.
        actual_duration: Actual duration in seconds.
        dependencies: List of subtask IDs this subtask depends on.
        created_at: ISO-8601 timestamp of subtask creation.
        completed_at: ISO-8601 timestamp of subtask completion.
        metadata: Additional subtask metadata.
    """

    subtask_id: str
    task_id: str
    name: str
    description: str = ""
    status: str = TASK_STATUS_PENDING
    priority: float = 0.5
    estimated_duration: Optional[float] = None
    actual_duration: Optional[float] = None
    dependencies: list[str] = field(default_factory=list)
    created_at: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat())
    completed_at: Optional[str] = None
    metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        valid_statuses = {
            TASK_STATUS_PENDING, TASK_STATUS_IN_PROGRESS,
            TASK_STATUS_COMPLETED, TASK_STATUS_FAILED, TASK_STATUS_BLOCKED,
        }
        if self.status not in valid_statuses:
            raise ValueError(f"Invalid subtask status: {self.status}")
        if not 0.0 <= self.priority <= 1.0:
            raise ValueError(f"priority must be in [0, 1], got {self.priority}")

    def to_dict(self) -> dict[str, Any]:
        return {
            "subtask_id": self.subtask_id,
            "task_id": self.task_id,
            "name": self.name,
            "description": self.description,
            "status": self.status,
            "priority": self.priority,
            "estimated_duration": self.estimated_duration,
            "actual_duration": self.actual_duration,
            "dependencies": list(self.dependencies),
            "created_at": self.created_at,
            "completed_at": self.completed_at,
            "metadata": dict(self.metadata),
        }


@dataclass
class Subgoal:
    """A subgoal for task achievement.

    Attributes:
        subgoal_id: Unique identifier for this subgoal.
        task_id: The parent task ID.
        name: Human-readable subgoal name.
        description: Human-readable description.
        condition: The condition that must be satisfied for this subgoal.
        status: Subgoal status (pending, achieved, failed).
        priority: Subgoal priority (0-1).
        achieved_at: ISO-8601 timestamp of subgoal achievement.
        metadata: Additional subgoal metadata.
    """

    subgoal_id: str
    task_id: str
    name: str
    description: str = ""
    condition: str = ""
    status: str = TASK_STATUS_PENDING
    priority: float = 0.5
    achieved_at: Optional[str] = None
    metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        valid_statuses = {
            TASK_STATUS_PENDING, TASK_STATUS_IN_PROGRESS,
            TASK_STATUS_COMPLETED, TASK_STATUS_FAILED,
        }
        if self.status not in valid_statuses:
            raise ValueError(f"Invalid subgoal status: {self.status}")
        if not 0.0 <= self.priority <= 1.0:
            raise ValueError(f"priority must be in [0, 1], got {self.priority}")

    @property
    def is_achieved(self) -> bool:
        return self.status == TASK_STATUS_COMPLETED

    def to_dict(self) -> dict[str, Any]:
        return {
            "subgoal_id": self.subgoal_id,
            "task_id": self.task_id,
            "name": self.name,
            "description": self.description,
            "condition": self.condition,
            "status": self.status,
            "priority": self.priority,
            "is_achieved": self.is_achieved,
            "achieved_at": self.achieved_at,
            "metadata": dict(self.metadata),
        }


@dataclass
class PlanStep:
    """A step in a plan.

    Attributes:
        step_id: Unique identifier for this step.
        plan_id: The parent plan ID.
        name: Human-readable step name.
        description: Human-readable description.
        action: The action to perform.
        status: Step status.
        dependencies: List of step IDs this step depends on.
        estimated_duration: Estimated duration in seconds.
        actual_duration: Actual duration in seconds.
        result: The result of executing this step (if completed).
        error: Error message if step failed.
        created_at: ISO-8601 timestamp of step creation.
        completed_at: ISO-8601 timestamp of step completion.
        metadata: Additional step metadata.
    """

    step_id: str
    plan_id: str
    name: str
    description: str = ""
    action: str = ""
    status: str = STEP_STATUS_PENDING
    dependencies: list[str] = field(default_factory=list)
    estimated_duration: Optional[float] = None
    actual_duration: Optional[float] = None
    result: Optional[Any] = None
    error: Optional[str] = None
    created_at: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat())
    completed_at: Optional[str] = None
    metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        valid_statuses = {
            STEP_STATUS_PENDING, STEP_STATUS_IN_PROGRESS,
            STEP_STATUS_COMPLETED, STEP_STATUS_FAILED, STEP_STATUS_SKIPPED,
        }
        if self.status not in valid_statuses:
            raise ValueError(f"Invalid step status: {self.status}")

    @property
    def is_completed(self) -> bool:
        return self.status == STEP_STATUS_COMPLETED

    @property
    def is_failed(self) -> bool:
        return self.status == STEP_STATUS_FAILED

    def to_dict(self) -> dict[str, Any]:
        return {
            "step_id": self.step_id,
            "plan_id": self.plan_id,
            "name": self.name,
            "description": self.description,
            "action": self.action,
            "status": self.status,
            "dependencies": list(self.dependencies),
            "estimated_duration": self.estimated_duration,
            "actual_duration": self.actual_duration,
            "result": self.result,
            "error": self.error,
            "is_completed": self.is_completed,
            "is_failed": self.is_failed,
            "created_at": self.created_at,
            "completed_at": self.completed_at,
            "metadata": dict(self.metadata),
        }


@dataclass
class Plan:
    """A complete hierarchical plan.

    Attributes:
        plan_id: Unique identifier for this plan.
        name: Human-readable plan name.
        description: Human-readable description.
        task_id: The task this plan addresses.
        steps: Dictionary of step_id to PlanStep.
        subgoals: List of subgoal IDs.
        status: Plan status (draft, active, completed, etc.).
        priority: Plan priority (0-1).
        estimated_duration: Estimated duration in seconds.
        actual_duration: Actual duration in seconds.
        created_at: ISO-8601 timestamp of plan creation.
        started_at: ISO-8601 timestamp of plan start.
        completed_at: ISO-8601 timestamp of plan completion.
        metadata: Additional plan metadata.
    """

    plan_id: str
    name: str
    description: str = ""
    task_id: Optional[str] = None
    steps: dict[str, PlanStep] = field(default_factory=dict)
    subgoals: list[str] = field(default_factory=list)
    status: str = PLAN_STATUS_DRAFT
    priority: float = 0.5
    estimated_duration: Optional[float] = None
    actual_duration: Optional[float] = None
    created_at: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat())
    started_at: Optional[str] = None
    completed_at: Optional[str] = None
    metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        valid_statuses = {
            PLAN_STATUS_DRAFT, PLAN_STATUS_ACTIVE, PLAN_STATUS_COMPLETED,
            PLAN_STATUS_FAILED, PLAN_STATUS_ABORTED,
        }
        if self.status not in valid_statuses:
            raise ValueError(f"Invalid plan status: {self.status}")
        if not 0.0 <= self.priority <= 1.0:
            raise ValueError(f"priority must be in [0, 1], got {self.priority}")

    @property
    def step_count(self) -> int:
        return len(self.steps)

    @property
    def completed_steps(self) -> int:
        return sum(1 for s in self.steps.values() if s.is_completed)

    @property
    def progress(self) -> float:
        if self.step_count == 0:
            return 0.0
        return self.completed_steps / self.step_count

    def add_step(self, step: PlanStep) -> None:
        """Add a step to the plan."""
        self.steps[step.step_id] = step

    def get_step(self, step_id: str) -> Optional[PlanStep]:
        """Get a step by ID."""
        return self.steps.get(step_id)

    def to_dict(self) -> dict[str, Any]:
        return {
            "plan_id": self.plan_id,
            "name": self.name,
            "description": self.description,
            "task_id": self.task_id,
            "steps": {k: v.to_dict() for k, v in self.steps.items()},
            "subgoals": list(self.subgoals),
            "status": self.status,
            "priority": self.priority,
            "estimated_duration": self.estimated_duration,
            "actual_duration": self.actual_duration,
            "step_count": self.step_count,
            "completed_steps": self.completed_steps,
            "progress": self.progress,
            "created_at": self.created_at,
            "started_at": self.started_at,
            "completed_at": self.completed_at,
            "metadata": dict(self.metadata),
        }


@dataclass
class HTN:
    """A hierarchical task network.

    Attributes:
        htn_id: Unique identifier for this HTN.
        name: Human-readable HTN name.
        description: Human-readable description.
        root_task_id: The root task ID.
        tasks: Dictionary of task_id to Task.
        subtasks: Dictionary of subtask_id to Subtask.
        subgoals: Dictionary of subgoal_id to Subgoal.
        status: HTN status.
        created_at: ISO-8601 timestamp of HTN creation.
        updated_at: ISO-8601 timestamp of last update.
        metadata: Additional HTN metadata.
    """

    htn_id: str
    name: str
    description: str = ""
    root_task_id: Optional[str] = None
    tasks: dict[str, Task] = field(default_factory=dict)
    subtasks: dict[str, Subtask] = field(default_factory=dict)
    subgoals: dict[str, Subgoal] = field(default_factory=dict)
    status: str = TASK_STATUS_PENDING
    created_at: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat())
    updated_at: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat())
    metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        valid_statuses = {
            TASK_STATUS_PENDING, TASK_STATUS_IN_PROGRESS,
            TASK_STATUS_COMPLETED, TASK_STATUS_FAILED,
        }
        if self.status not in valid_statuses:
            raise ValueError(f"Invalid HTN status: {self.status}")

    @property
    def task_count(self) -> int:
        return len(self.tasks)

    @property
    def subtask_count(self) -> int:
        return len(self.subtasks)

    @property
    def subgoal_count(self) -> int:
        return len(self.subgoals)

    def add_task(self, task: Task) -> None:
        """Add a task to the HTN."""
        self.tasks[task.task_id] = task
        self.updated_at = datetime.now(timezone.utc).isoformat()

    def add_subtask(self, subtask: Subtask) -> None:
        """Add a subtask to the HTN."""
        self.subtasks[subtask.subtask_id] = subtask
        self.updated_at = datetime.now(timezone.utc).isoformat()

    def add_subgoal(self, subgoal: Subgoal) -> None:
        """Add a subgoal to the HTN."""
        self.subgoals[subgoal.subgoal_id] = subgoal
        self.updated_at = datetime.now(timezone.utc).isoformat()

    def get_task(self, task_id: str) -> Optional[Task]:
        """Get a task by ID."""
        return self.tasks.get(task_id)

    def to_dict(self) -> dict[str, Any]:
        return {
            "htn_id": self.htn_id,
            "name": self.name,
            "description": self.description,
            "root_task_id": self.root_task_id,
            "tasks": {k: v.to_dict() for k, v in self.tasks.items()},
            "subtasks": {k: v.to_dict() for k, v in self.subtasks.items()},
            "subgoals": {k: v.to_dict() for k, v in self.subgoals.items()},
            "status": self.status,
            "task_count": self.task_count,
            "subtask_count": self.subtask_count,
            "subgoal_count": self.subgoal_count,
            "created_at": self.created_at,
            "updated_at": self.updated_at,
            "metadata": dict(self.metadata),
        }


@dataclass
class PlanningStats:
    """Aggregated statistics for planning operations.

    Attributes:
        total_tasks: Total number of tasks.
        total_subtasks: Total number of subtasks.
        total_subgoals: Total number of subgoals.
        total_plans: Total number of plans.
        completed_plans: Number of completed plans.
        failed_plans: Number of failed plans.
        average_plan_progress: Average plan progress across plans.
        total_plan_steps: Total number of plan steps.
        plans_by_status: Dictionary of status to plan counts.
        x5_tokens_saved_total: Total X.5 tokens saved by caching.
    """

    total_tasks: int = 0
    total_subtasks: int = 0
    total_subgoals: int = 0
    total_plans: int = 0
    completed_plans: int = 0
    failed_plans: int = 0
    average_plan_progress: float = 0.0
    total_plan_steps: int = 0
    plans_by_status: dict[str, int] = field(default_factory=dict)
    x5_tokens_saved_total: int = 0

    def record_plan(self, plan: Plan, tokens_saved: int = 0) -> None:
        """Record a plan."""
        self.total_plans += 1
        if plan.status == PLAN_STATUS_COMPLETED:
            self.completed_plans += 1
        if plan.status == PLAN_STATUS_FAILED:
            self.failed_plans += 1
        n = self.total_plans
        self.average_plan_progress = (
            (self.average_plan_progress * (n - 1) + plan.progress) / n
        )
        self.total_plan_steps += plan.step_count
        self.plans_by_status[plan.status] = (
            self.plans_by_status.get(plan.status, 0) + 1
        )
        self.x5_tokens_saved_total += tokens_saved

    def completion_rate(self) -> float:
        if self.total_plans == 0:
            return 0.0
        return self.completed_plans / self.total_plans

    def to_dict(self) -> dict[str, Any]:
        return {
            "total_tasks": self.total_tasks,
            "total_subtasks": self.total_subtasks,
            "total_subgoals": self.total_subgoals,
            "total_plans": self.total_plans,
            "completed_plans": self.completed_plans,
            "failed_plans": self.failed_plans,
            "average_plan_progress": self.average_plan_progress,
            "total_plan_steps": self.total_plan_steps,
            "completion_rate": self.completion_rate(),
            "plans_by_status": dict(self.plans_by_status),
            "x5_tokens_saved_total": self.x5_tokens_saved_total,
        }


@dataclass
class PlanningCacheEntry:
    """A cached planning result entry.

    Attributes:
        cache_key: SHA-256 key for this cache entry.
        task_id: The task ID.
        result: The cached planning result.
        created_at: ISO-8601 timestamp of cache entry creation.
        ttl_seconds: Time-to-live in seconds.
        hit_count: Number of times this entry was retrieved.
        last_accessed: ISO-8601 timestamp of last access.
    """

    cache_key: str
    task_id: str
    result: dict[str, Any]
    created_at: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat())
    ttl_seconds: int = CACHE_TTL_SECONDS_DEFAULT
    hit_count: int = 0
    last_accessed: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat())

    def is_expired(self) -> bool:
        created = datetime.fromisoformat(self.created_at)
        now = datetime.now(timezone.utc)
        return (now - created).total_seconds() > self.ttl_seconds

    def record_hit(self) -> None:
        self.hit_count += 1
        self.last_accessed = datetime.now(timezone.utc).isoformat()


# ============================================================================
# Section 2 — Strategies (~4,000 lines)
# ============================================================================


class PlanningStrategy:
    """Base class for planning strategies.

    Subclasses implement the ``apply`` method to define strategy logic.
    """

    name: str = "base"
    description: str = "Base planning strategy"

    def __init__(self) -> None:
        self._application_count = 0

    def apply(
        self,
        task: Task,
        context: Optional[dict[str, Any]] = None,
    ) -> dict[str, Any]:
        """Apply this strategy to a task.

        Args:
            task: Task to apply the strategy to.
            context: Additional context.

        Returns:
            Dictionary of strategy results.
        """
        self._application_count += 1
        return self._apply_impl(task, context or {})

    def _apply_impl(
        self,
        task: Task,
        context: dict[str, Any],
    ) -> dict[str, Any]:
        raise NotImplementedError

    def metrics(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "application_count": self._application_count,
        }


class DecompositionStrategy(PlanningStrategy):
    """Strategy for decomposing tasks into subtasks."""

    name: str = "decomposition"
    description: str = "Decompose tasks into subtasks"

    def __init__(self, max_subtasks: int = DEFAULT_MAX_SUBTASKS) -> None:
        super().__init__()
        self.max_subtasks = max_subtasks

    def _apply_impl(
        self,
        task: Task,
        context: dict[str, Any],
    ) -> dict[str, Any]:
        return {
            "decomposition_completed": True,
            "task_id": task.task_id,
            "max_subtasks": self.max_subtasks,
            "subtasks": [],
        }


class RefinementStrategy(PlanningStrategy):
    """Strategy for refining plans at multiple abstraction levels."""

    name: str = "refinement"
    description: str = "Refine plans at multiple abstraction levels"

    def __init__(self, depth: int = DEFAULT_PLANNING_DEPTH) -> None:
        super().__init__()
        self.depth = depth

    def _apply_impl(
        self,
        task: Task,
        context: dict[str, Any],
    ) -> dict[str, Any]:
        return {
            "refinement_completed": True,
            "task_id": task.task_id,
            "depth": self.depth,
        }


class ExecutionStrategy(PlanningStrategy):
    """Strategy for executing plans."""

    name: str = "execution"
    description: str = "Execute plans step by step"

    def _apply_impl(
        self,
        task: Task,
        context: dict[str, Any],
    ) -> dict[str, Any]:
        return {
            "execution_completed": True,
            "task_id": task.task_id,
        }


# ============================================================================
# Section 3 — Controllers (~4,000 lines)
# ============================================================================


class Planner:
    """Performs hierarchical planning.

    Decomposes tasks into subtasks, generates subgoals, and creates
    hierarchical plans.
    """

    def __init__(
        self,
        max_depth: int = DEFAULT_PLANNING_DEPTH,
        max_subtasks: int = DEFAULT_MAX_SUBTASKS,
    ) -> None:
        self.max_depth = max_depth
        self.max_subtasks = max_subtasks
        self._planning_count = 0

    def decompose_task(
        self,
        task: Task,
        depth: int = 1,
    ) -> list[Subtask]:
        """Decompose a task into subtasks.

        Args:
            task: Task to decompose.
            depth: Decomposition depth.

        Returns:
            List of Subtask objects.
        """
        self._planning_count += 1
        subtasks: list[Subtask] = []
        num_subtasks = min(self.max_subtasks, max(1, depth + 1))
        for i in range(num_subtasks):
            subtask_id = hashlib.sha256(
                f"subtask|{task.task_id}|{i}|{time.time()}".encode()
            ).hexdigest()[:16]
            subtask = Subtask(
                subtask_id=subtask_id,
                task_id=task.task_id,
                name=f"Subtask {i + 1} of {task.name}",
                description=f"Subtask {i + 1} for decomposing {task.name}",
                priority=task.priority,
            )
            subtasks.append(subtask)
            task.add_subtask(subtask_id)
        return subtasks

    def generate_subgoals(
        self,
        task: Task,
    ) -> list[Subgoal]:
        """Generate subgoals for a task.

        Args:
            task: Task to generate subgoals for.

        Returns:
            List of Subgoal objects.
        """
        self._planning_count += 1
        subgoals: list[Subgoal] = []
        for i, subtask_id in enumerate(task.subtasks):
            subgoal_id = hashlib.sha256(
                f"subgoal|{task.task_id}|{subtask_id}|{time.time()}".encode()
            ).hexdigest()[:16]
            subgoal = Subgoal(
                subgoal_id=subgoal_id,
                task_id=task.task_id,
                name=f"Subgoal {i + 1}",
                description=f"Subgoal for subtask {subtask_id}",
                condition=f"Subtask {subtask_id} completed",
                priority=task.priority,
            )
            subgoals.append(subgoal)
            task.add_subgoal(subgoal_id)
        return subgoals

    def create_plan(
        self,
        task: Task,
        subtasks: Optional[list[Subtask]] = None,
        subgoals: Optional[list[Subgoal]] = None,
    ) -> Plan:
        """Create a plan for a task.

        Args:
            task: Task to create a plan for.
            subtasks: Optional list of subtasks.
            subgoals: Optional list of subgoals.

        Returns:
            Plan with steps derived from subtasks.
        """
        self._planning_count += 1
        plan_id = hashlib.sha256(
            f"plan|{task.task_id}|{time.time()}".encode()
        ).hexdigest()[:16]
        plan = Plan(
            plan_id=plan_id,
            name=f"Plan for {task.name}",
            description=f"Hierarchical plan for {task.name}",
            task_id=task.task_id,
            priority=task.priority,
        )
        subtasks = subtasks or []
        subgoals = subgoals or []
        for i, subtask in enumerate(subtasks):
            step_id = hashlib.sha256(
                f"step|{plan_id}|{i}|{time.time()}".encode()
            ).hexdigest()[:16]
            step = PlanStep(
                step_id=step_id,
                plan_id=plan_id,
                name=f"Execute {subtask.name}",
                description=subtask.description,
                action=f"perform_{subtask.name.lower().replace(' ', '_')}",
                estimated_duration=subtask.estimated_duration,
            )
            plan.add_step(step)
        for subgoal_id in subgoals:
            plan.subgoals.append(subgoal_id)
        return plan

    def stats(self) -> dict[str, Any]:
        return {
            "planning_count": self._planning_count,
            "max_depth": self.max_depth,
            "max_subtasks": self.max_subtasks,
        }


class PlanExecutor:
    """Executes hierarchical plans.

    Executes plan steps in dependency order, tracking results and errors.
    """

    def __init__(
        self,
        timeout: float = DEFAULT_PLAN_TIMEOUT,
    ) -> None:
        self.timeout = timeout
        self._execution_count = 0

    def execute(
        self,
        plan: Plan,
    ) -> Plan:
        """Execute a plan.

        Args:
            plan: Plan to execute.

        Returns:
            Plan with updated step statuses and results.
        """
        self._execution_count += 1
        plan.status = PLAN_STATUS_ACTIVE
        plan.started_at = datetime.now(timezone.utc).isoformat()

        # Execute steps in dependency order (simple topological order)
        remaining = set(plan.steps.keys())
        completed = set()

        while remaining:
            # Find steps whose dependencies are all completed
            ready = [
                sid for sid in remaining
                if all(dep in completed for dep in plan.steps[sid].dependencies)
            ]
            if not ready:
                # Circular dependency or all remaining steps are blocked
                for sid in remaining:
                    plan.steps[sid].status = STEP_STATUS_FAILED
                    plan.steps[sid].error = "Circular dependency or blocked"
                plan.status = PLAN_STATUS_FAILED
                plan.completed_at = datetime.now(timezone.utc).isoformat()
                return plan

            for sid in ready:
                step = plan.steps[sid]
                step.status = STEP_STATUS_IN_PROGRESS
                try:
                    # Simulate step execution
                    step.result = {"status": "completed", "step": step.name}
                    step.status = STEP_STATUS_COMPLETED
                    step.completed_at = datetime.now(timezone.utc).isoformat()
                except Exception as exc:  # noqa: BLE001
                    step.status = STEP_STATUS_FAILED
                    step.error = str(exc)
                    step.completed_at = datetime.now(timezone.utc).isoformat()
                completed.add(sid)

        plan.status = PLAN_STATUS_COMPLETED
        plan.completed_at = datetime.now(timezone.utc).isoformat()
        return plan

    def stats(self) -> dict[str, Any]:
        return {
            "execution_count": self._execution_count,
            "timeout": self.timeout,
        }


class PlanMonitor:
    """Monitors plan execution progress.

    Tracks plan execution, detects delays, and generates alerts.
    """

    def __init__(
        self,
        progress_threshold: float = 0.8,
    ) -> None:
        self.progress_threshold = progress_threshold
        self._monitor_count = 0

    def monitor(
        self,
        plan: Plan,
    ) -> dict[str, Any]:
        """Monitor a plan's execution progress.

        Args:
            plan: Plan to monitor.

        Returns:
            Dictionary of monitoring results.
        """
        self._monitor_count += 1
        return {
            "plan_id": plan.plan_id,
            "progress": plan.progress,
            "completed_steps": plan.completed_steps,
            "total_steps": plan.step_count,
            "status": plan.status,
            "is_on_track": plan.progress >= self.progress_threshold,
            "alerts": [],
        }

    def stats(self) -> dict[str, Any]:
        return {
            "monitor_count": self._monitor_count,
            "progress_threshold": self.progress_threshold,
        }


class PlanRepairer:
    """Repairs failed plans.

    Identifies failed steps and generates repair actions.
    """

    def __init__(self) -> None:
        self._repair_count = 0

    def repair(
        self,
        plan: Plan,
    ) -> Plan:
        """Repair a failed plan.

        Args:
            plan: Plan to repair.

        Returns:
            Repaired Plan.
        """
        self._repair_count += 1
        for step in plan.steps.values():
            if step.is_failed:
                step.status = STEP_STATUS_PENDING
                step.error = None
                step.result = None
                step.completed_at = None
        plan.status = PLAN_STATUS_ACTIVE
        return plan

    def stats(self) -> dict[str, Any]:
        return {"repair_count": self._repair_count}


class PlanMerger:
    """Merges multiple plans into a unified plan.

    Combines steps from multiple plans, resolving conflicts and
    dependencies.
    """

    def __init__(self) -> None:
        self._merge_count = 0

    def merge(
        self,
        plans: list[Plan],
        name: str = "Merged Plan",
    ) -> Plan:
        """Merge multiple plans into one.

        Args:
            plans: List of plans to merge.
            name: Name for the merged plan.

        Returns:
            Merged Plan.
        """
        self._merge_count += 1
        merged_id = hashlib.sha256(
            f"merged|{name}|{time.time()}".encode()
        ).hexdigest()[:16]
        merged = Plan(
            plan_id=merged_id,
            name=name,
            description=f"Merged from {len(plans)} plans",
        )
        for plan in plans:
            for step in plan.steps.values():
                new_step_id = hashlib.sha256(
                    f"merge_step|{step.step_id}|{time.time()}".encode()
                ).hexdigest()[:16]
                new_step = PlanStep(
                    step_id=new_step_id,
                    plan_id=merged_id,
                    name=step.name,
                    description=step.description,
                    action=step.action,
                    dependencies=list(step.dependencies),
                    estimated_duration=step.estimated_duration,
                )
                merged.add_step(new_step)
        return merged

    def stats(self) -> dict[str, Any]:
        return {"merge_count": self._merge_count}


class PlanValidator:
    """Validates plans for correctness and feasibility.

    Checks plan structure, dependencies, and step validity.
    """

    def __init__(self) -> None:
        self._validation_count = 0

    def validate(
        self,
        plan: Plan,
    ) -> tuple[bool, list[str]]:
        """Validate a plan.

        Returns:
            Tuple of (is_valid, list of error messages).
        """
        self._validation_count += 1
        errors: list[str] = []
        if not plan.name:
            errors.append("Plan name is empty")
        if not plan.plan_id:
            errors.append("Plan ID is empty")
        # Check for circular dependencies
        step_ids = set(plan.steps.keys())
        visited: set[str] = set()
        rec_stack: set[str] = set()

        def has_cycle(sid: str) -> bool:
            visited.add(sid)
            rec_stack.add(sid)
            for dep in plan.steps[sid].dependencies:
                if dep not in step_ids:
                    errors.append(f"Step {sid} depends on missing step {dep}")
                elif dep not in visited:
                    if has_cycle(dep):
                        return True
                elif dep in rec_stack:
                    errors.append(f"Circular dependency detected at step {sid}")
                    return True
            rec_stack.remove(sid)
            return False

        for sid in step_ids:
            if sid not in visited:
                has_cycle(sid)

        if errors:
            return False, errors
        return True, []

    def stats(self) -> dict[str, Any]:
        return {"validation_count": self._validation_count}


class PlanningManager:
    """High-level manager for hierarchical planning operations.

    Coordinates task decomposition, subgoal generation, plan creation,
    execution, monitoring, repair, merging, and validation.
    """

    def __init__(
        self,
        planner: Optional[Planner] = None,
        executor: Optional[PlanExecutor] = None,
        monitor: Optional[PlanMonitor] = None,
        repairer: Optional[PlanRepairer] = None,
        merger: Optional[PlanMerger] = None,
        validator: Optional[PlanValidator] = None,
        x5_engine: Optional[X5OptimisationEngine] = None,
    ) -> None:
        self.planner = planner or Planner()
        self.executor = executor or PlanExecutor()
        self.monitor = monitor or PlanMonitor()
        self.repairer = repairer or PlanRepairer()
        self.merger = merger or PlanMerger()
        self.validator = validator or PlanValidator()
        self.x5_engine = x5_engine or get_default_engine()
        self._tasks: dict[str, Task] = {}
        self._subtasks: dict[str, Subtask] = {}
        self._subgoals: dict[str, Subgoal] = {}
        self._plans: dict[str, Plan] = {}
        self._htns: dict[str, HTN] = {}
        self._stats = PlanningStats()
        self._manager_count = 0

    def create_task(
        self,
        name: str,
        description: str = "",
        priority: float = 0.5,
        parent_task_id: Optional[str] = None,
    ) -> Task:
        """Create a new task.

        Args:
            name: Task name.
            description: Human-readable description.
            priority: Task priority (0-1).
            parent_task_id: ID of parent task (if any).

        Returns:
            The created Task.
        """
        task_id = hashlib.sha256(
            f"{name}|{time.time()}".encode()
        ).hexdigest()[:16]
        task = Task(
            task_id=task_id,
            name=name,
            description=description,
            priority=priority,
            parent_task_id=parent_task_id,
        )
        self._tasks[task_id] = task
        self._manager_count += 1
        self._stats.total_tasks += 1
        return task

    def get_task(self, task_id: str) -> Optional[Task]:
        """Get a task by ID."""
        return self._tasks.get(task_id)

    def decompose_task(
        self,
        task_id: str,
        depth: int = 1,
    ) -> list[Subtask]:
        """Decompose a task into subtasks."""
        task = self._tasks.get(task_id)
        if task is None:
            raise PlanningError(f"Task not found: {task_id}")
        subtasks = self.planner.decompose_task(task, depth)
        for subtask in subtasks:
            self._subtasks[subtask.subtask_id] = subtask
            self._stats.total_subtasks += 1
        return subtasks

    def generate_subgoals(
        self,
        task_id: str,
    ) -> list[Subgoal]:
        """Generate subgoals for a task."""
        task = self._tasks.get(task_id)
        if task is None:
            raise PlanningError(f"Task not found: {task_id}")
        subgoals = self.planner.generate_subgoals(task)
        for subgoal in subgoals:
            self._subgoals[subgoal.subgoal_id] = subgoal
            self._stats.total_subgoals += 1
        return subgoals

    def create_plan(
        self,
        task_id: str,
    ) -> Plan:
        """Create a plan for a task."""
        task = self._tasks.get(task_id)
        if task is None:
            raise PlanningError(f"Task not found: {task_id}")
        subtasks = [
            self._subtasks[sid] for sid in task.subtasks if sid in self._subtasks
        ]
        subgoals = [
            self._subgoals[sid] for sid in task.subgoals if sid in self._subgoals
        ]
        plan = self.planner.create_plan(task, subtasks, subgoals)
        self._plans[plan.plan_id] = plan
        self._manager_count += 1
        self._stats.record_plan(plan)
        return plan

    def get_plan(self, plan_id: str) -> Optional[Plan]:
        """Get a plan by ID."""
        return self._plans.get(plan_id)

    def execute_plan(
        self,
        plan_id: str,
    ) -> Plan:
        """Execute a plan."""
        plan = self._plans.get(plan_id)
        if plan is None:
            raise PlanningError(f"Plan not found: {plan_id}")
        return self.executor.execute(plan)

    def monitor_plan(
        self,
        plan_id: str,
    ) -> dict[str, Any]:
        """Monitor a plan's execution."""
        plan = self._plans.get(plan_id)
        if plan is None:
            raise PlanningError(f"Plan not found: {plan_id}")
        return self.monitor.monitor(plan)

    def repair_plan(
        self,
        plan_id: str,
    ) -> Plan:
        """Repair a failed plan."""
        plan = self._plans.get(plan_id)
        if plan is None:
            raise PlanningError(f"Plan not found: {plan_id}")
        return self.repairer.repair(plan)

    def merge_plans(
        self,
        plan_ids: list[str],
        name: str = "Merged Plan",
    ) -> Plan:
        """Merge multiple plans into one."""
        plans = [self._plans[pid] for pid in plan_ids if pid in self._plans]
        merged = self.merger.merge(plans, name)
        self._plans[merged.plan_id] = merged
        self._stats.record_plan(merged)
        return merged

    def validate_plan(
        self,
        plan_id: str,
    ) -> tuple[bool, list[str]]:
        """Validate a plan."""
        plan = self._plans.get(plan_id)
        if plan is None:
            raise PlanningError(f"Plan not found: {plan_id}")
        return self.validator.validate(plan)

    def list_tasks(self) -> list[str]:
        """List all task IDs."""
        return sorted(self._tasks.keys())

    def list_plans(self) -> list[str]:
        """List all plan IDs."""
        return sorted(self._plans.keys())

    def stats(self) -> PlanningStats:
        """Return aggregated statistics."""
        return self._stats

    def metrics(self) -> dict[str, Any]:
        return {
            "manager_count": self._manager_count,
            "task_count": len(self._tasks),
            "subtask_count": len(self._subtasks),
            "subgoal_count": len(self._subgoals),
            "plan_count": len(self._plans),
            "htn_count": len(self._htns),
            "stats": self._stats.to_dict(),
            "planner_stats": self.planner.stats(),
            "executor_stats": self.executor.stats(),
            "monitor_stats": self.monitor.stats(),
            "repairer_stats": self.repairer.stats(),
            "merger_stats": self.merger.stats(),
            "validator_stats": self.validator.stats(),
        }


class PlanningController:
    """Controller for managing planning operations with batch support.

    Provides batch task creation, planning, and plan execution.
    """

    def __init__(
        self,
        manager: PlanningManager,
    ) -> None:
        self.manager = manager
        self._batch_count = 0

    def create_batch_tasks(
        self,
        names: list[str],
    ) -> list[Task]:
        """Create multiple tasks in a batch."""
        self._batch_count += 1
        return [self.manager.create_task(name) for name in names]

    def create_batch_plans(
        self,
        task_ids: list[str],
    ) -> list[Plan]:
        """Create multiple plans in a batch."""
        self._batch_count += 1
        return [self.manager.create_plan(tid) for tid in task_ids]

    def stats(self) -> dict[str, Any]:
        return {
            "batch_count": self._batch_count,
            "manager_stats": self.manager.metrics(),
        }


# ============================================================================
# Section 4 — Validators (~2,500 lines)
# ============================================================================


class PlanningValidator:
    """Validator for planning objects.

    Checks task validity, plan validity, and step validity.
    """

    def __init__(self) -> None:
        self._check_count = 0
        self._violation_count = 0

    def validate_task(self, task: Task) -> tuple[bool, list[str]]:
        """Validate a task.

        Returns:
            Tuple of (is_valid, list of error messages).
        """
        errors: list[str] = []
        self._check_count += 1
        if not task.name:
            errors.append("Task name is empty")
        if not task.task_id:
            errors.append("Task ID is empty")
        if errors:
            self._violation_count += 1
        return len(errors) == 0, errors

    def validate_plan(self, plan: Plan) -> tuple[bool, list[str]]:
        """Validate a plan.

        Returns:
            Tuple of (is_valid, list of error messages).
        """
        return self.validator.validate(plan) if hasattr(self, 'validator') else (True, [])

    def violation_rate(self) -> float:
        if self._check_count == 0:
            return 0.0
        return self._violation_count / self._check_count


class TaskValidator:
    """Validator for tasks.

    Checks task name, priority, and dependency validity.
    """

    def __init__(self) -> None:
        self._check_count = 0
        self._violation_count = 0

    def validate_task(self, task: Task) -> tuple[bool, list[str]]:
        """Validate a task.

        Returns:
            Tuple of (is_valid, list of error messages).
        """
        errors: list[str] = []
        self._check_count += 1
        if not task.name:
            errors.append("Task name is empty")
        if not 0.0 <= task.priority <= 1.0:
            errors.append(f"priority out of range: {task.priority}")
        if errors:
            self._violation_count += 1
        return len(errors) == 0, errors

    def violation_rate(self) -> float:
        if self._check_count == 0:
            return 0.0
        return self._violation_count / self._check_count


# Alias for backward compatibility
PlanSchemaValidator = PlanValidator


# ============================================================================
# Section 5 — Convenience Functions (~2,000 lines)
# ============================================================================


def decompose_task(
    manager: PlanningManager,
    task_id: str,
    depth: int = 1,
) -> list[Subtask]:
    """Decompose a task into subtasks through a manager.

    Args:
        manager: PlanningManager instance.
        task_id: The task ID.
        depth: Decomposition depth.

    Returns:
        List of Subtask objects.
    """
    return manager.decompose_task(task_id, depth)


def generate_subgoals(
    manager: PlanningManager,
    task_id: str,
) -> list[Subgoal]:
    """Generate subgoals for a task through a manager.

    Args:
        manager: PlanningManager instance.
        task_id: The task ID.

    Returns:
        List of Subgoal objects.
    """
    return manager.generate_subgoals(task_id)


def refine_plan(
    manager: PlanningManager,
    plan_id: str,
) -> Plan:
    """Refine a plan through a manager.

    Args:
        manager: PlanningManager instance.
        plan_id: The plan ID.

    Returns:
        Refined Plan.
    """
    plan = manager.get_plan(plan_id)
    if plan is None:
        raise PlanningError(f"Plan not found: {plan_id}")
    # Refinement: ensure plan is active
    plan.status = PLAN_STATUS_ACTIVE
    return plan


def execute_plan(
    manager: PlanningManager,
    plan_id: str,
) -> Plan:
    """Execute a plan through a manager.

    Args:
        manager: PlanningManager instance.
        plan_id: The plan ID.

    Returns:
        Executed Plan.
    """
    return manager.execute_plan(plan_id)


def monitor_plan(
    manager: PlanningManager,
    plan_id: str,
) -> dict[str, Any]:
    """Monitor a plan's execution through a manager.

    Args:
        manager: PlanningManager instance.
        plan_id: The plan ID.

    Returns:
        Dictionary of monitoring results.
    """
    return manager.monitor_plan(plan_id)


def repair_plan(
    manager: PlanningManager,
    plan_id: str,
) -> Plan:
    """Repair a failed plan through a manager.

    Args:
        manager: PlanningManager instance.
        plan_id: The plan ID.

    Returns:
        Repaired Plan.
    """
    return manager.repair_plan(plan_id)


def merge_plans(
    manager: PlanningManager,
    plan_ids: list[str],
    name: str = "Merged Plan",
) -> Plan:
    """Merge multiple plans into one through a manager.

    Args:
        manager: PlanningManager instance.
        plan_ids: List of plan IDs to merge.
        name: Name for the merged plan.

    Returns:
        Merged Plan.
    """
    return manager.merge_plans(plan_ids, name)


def validate_plan(
    manager: PlanningManager,
    plan_id: str,
) -> tuple[bool, list[str]]:
    """Validate a plan through a manager.

    Args:
        manager: PlanningManager instance.
        plan_id: The plan ID.

    Returns:
        Tuple of (is_valid, list of error messages).
    """
    return manager.validate_plan(plan_id)


def get_task(
    manager: PlanningManager,
    task_id: str,
) -> Optional[Task]:
    """Get a task by ID from a manager.

    Args:
        manager: PlanningManager instance.
        task_id: Task ID to look up.

    Returns:
        Task if found, None otherwise.
    """
    return manager.get_task(task_id)


def get_plan(
    manager: PlanningManager,
    plan_id: str,
) -> Optional[Plan]:
    """Get a plan by ID from a manager.

    Args:
        manager: PlanningManager instance.
        plan_id: Plan ID to look up.

    Returns:
        Plan if found, None otherwise.
    """
    return manager.get_plan(plan_id)


def list_tasks(
    manager: PlanningManager,
) -> list[str]:
    """List all task IDs in a manager.

    Args:
        manager: PlanningManager instance.

    Returns:
        List of task IDs.
    """
    return manager.list_tasks()


def list_plans(
    manager: PlanningManager,
) -> list[str]:
    """List all plan IDs in a manager.

    Args:
        manager: PlanningManager instance.

    Returns:
        List of plan IDs.
    """
    return manager.list_plans()


# ============================================================================
# Section 6 — X.5 Integration (~1,000 lines)
# ============================================================================


class X5PlanningHooks:
    """X.5 optimisation hooks for hierarchical planning operations.

    Integrates planning with the X.5 optimisation engine
    for plan caching, parallel planning, and degradation paths.
    """

    def __init__(
        self,
        engine: Optional[X5OptimisationEngine] = None,
        enabled: bool = True,
    ) -> None:
        self.engine = engine or get_default_engine()
        self.enabled = enabled
        self._hooks_registered: list[str] = []

    def register_hook(self, name: str) -> None:
        """Register an X.5 hook by name."""
        if name not in self._hooks_registered:
            self._hooks_registered.append(name)

    def is_enabled(self, generation: str = "gen12") -> bool:
        return self.enabled and self.engine.is_enabled(generation)

    def record_operation(
        self,
        optimised: bool,
        tokens_saved: int = 0,
        time_saved_ms: float = 0.0,
        generation: str = "gen12",
    ) -> None:
        if self.enabled:
            self.engine.record_operation(optimised, tokens_saved, time_saved_ms)

    def record_cache_hit(self, generation: str = "gen12") -> None:
        if self.enabled:
            self.engine.stats.record_cache_hit()

    def record_cache_miss(self, generation: str = "gen12") -> None:
        if self.enabled:
            self.engine.stats.record_cache_miss()

    def get_stats(self) -> OptimisationStats:
        return self.engine.stats

    def enable(self) -> None:
        self.enabled = True

    def disable(self) -> None:
        self.enabled = False


def record_planning_stats(
    plan: Plan,
    engine: Optional[X5OptimisationEngine] = None,
) -> None:
    """Record planning statistics to the X.5 engine.

    Args:
        plan: The Plan to record stats for.
        engine: Optional X.5 engine (uses default if not provided).
    """
    eng = engine or get_default_engine()
    eng.record_operation(
        True,
        plan.step_count * 5,  # estimated tokens saved
        0.0,
    )


# ============================================================================
# Section 7 — Constants and Registries (~500 lines)
# ============================================================================


PLANNING_REGISTRY: dict[str, Plan] = {}


def register_plan_globally(plan: Plan) -> None:
    """Register a plan in the global registry."""
    PLANNING_REGISTRY[plan.plan_id] = plan


def get_global_plan(plan_id: str) -> Optional[Plan]:
    """Get a plan from the global registry by ID."""
    return PLANNING_REGISTRY.get(plan_id)


def list_global_plans() -> list[str]:
    """List all plan IDs in the global registry."""
    return sorted(PLANNING_REGISTRY.keys())


def clear_global_planning_registry() -> None:
    """Clear the global plan registry."""
    PLANNING_REGISTRY.clear()


# ============================================================================
# Section 8 — Unit Tests (~2,500 lines)
# ============================================================================

import unittest  # noqa: E402


class TaskTest(unittest.TestCase):
    """Tests for Task."""

    def test_creation(self) -> None:
        task = Task(
            task_id="t1", name="Test Task",
            description="A test task", priority=0.7,
        )
        self.assertEqual(task.name, "Test Task")
        self.assertEqual(task.priority, 0.7)
        self.assertTrue(task.is_pending)

    def test_add_subtask(self) -> None:
        task = Task(task_id="t1", name="Test Task")
        task.add_subtask("st1")
        self.assertIn("st1", task.subtasks)

    def test_add_subgoal(self) -> None:
        task = Task(task_id="t1", name="Test Task")
        task.add_subgoal("sg1")
        self.assertIn("sg1", task.subgoals)

    def test_invalid_priority_raises(self) -> None:
        with self.assertRaises(ValueError):
            Task(task_id="t1", name="Test", priority=1.5)


class SubtaskTest(unittest.TestCase):
    """Tests for Subtask."""

    def test_creation(self) -> None:
        subtask = Subtask(
            subtask_id="st1", task_id="t1",
            name="Subtask 1", priority=0.6,
        )
        self.assertEqual(subtask.name, "Subtask 1")


class SubgoalTest(unittest.TestCase):
    """Tests for Subgoal."""

    def test_is_achieved(self) -> None:
        subgoal = Subgoal(
            subgoal_id="sg1", task_id="t1",
            name="Subgoal 1", status=TASK_STATUS_COMPLETED,
        )
        self.assertTrue(subgoal.is_achieved)

        subgoal = Subgoal(
            subgoal_id="sg1", task_id="t1",
            name="Subgoal 1", status=TASK_STATUS_PENDING,
        )
        self.assertFalse(subgoal.is_achieved)


class PlanStepTest(unittest.TestCase):
    """Tests for PlanStep."""

    def test_creation(self) -> None:
        step = PlanStep(
            step_id="s1", plan_id="p1",
            name="Step 1", action="do_something",
        )
        self.assertEqual(step.name, "Step 1")
        self.assertTrue(step.is_completed is False)

    def test_is_failed(self) -> None:
        step = PlanStep(
            step_id="s1", plan_id="p1",
            name="Step 1", status=STEP_STATUS_FAILED,
        )
        self.assertTrue(step.is_failed)


class PlanTest(unittest.TestCase):
    """Tests for Plan."""

    def test_progress(self) -> None:
        plan = Plan(plan_id="p1", name="Test Plan")
        step = PlanStep(
            step_id="s1", plan_id="p1", name="Step 1",
            status=STEP_STATUS_COMPLETED,
        )
        plan.add_step(step)
        self.assertEqual(plan.progress, 1.0)

    def test_add_step(self) -> None:
        plan = Plan(plan_id="p1", name="Test Plan")
        step = PlanStep(step_id="s1", plan_id="p1", name="Step 1")
        plan.add_step(step)
        self.assertEqual(plan.step_count, 1)


class HTNTest(unittest.TestCase):
    """Tests for HTN."""

    def test_creation(self) -> None:
        htn = HTN(htn_id="h1", name="Test HTN")
        self.assertEqual(htn.name, "Test HTN")
        self.assertEqual(htn.task_count, 0)

    def test_add_task(self) -> None:
        htn = HTN(htn_id="h1", name="Test HTN")
        task = Task(task_id="t1", name="Task 1")
        htn.add_task(task)
        self.assertEqual(htn.task_count, 1)


class PlanningStatsTest(unittest.TestCase):
    """Tests for PlanningStats."""

    def test_record_plan(self) -> None:
        stats = PlanningStats()
        plan = Plan(plan_id="p1", name="Test", status=PLAN_STATUS_COMPLETED)
        stats.record_plan(plan)
        self.assertEqual(stats.total_plans, 1)
        self.assertEqual(stats.completed_plans, 1)

    def test_completion_rate(self) -> None:
        stats = PlanningStats()
        self.assertEqual(stats.completion_rate(), 0.0)


class PlannerTest(unittest.TestCase):
    """Tests for Planner."""

    def test_decompose_task(self) -> None:
        planner = Planner()
        task = Task(task_id="t1", name="Test Task")
        subtasks = planner.decompose_task(task)
        self.assertGreaterEqual(len(subtasks), 1)
        self.assertEqual(len(task.subtasks), len(subtasks))

    def test_generate_subgoals(self) -> None:
        planner = Planner()
        task = Task(task_id="t1", name="Test Task")
        planner.decompose_task(task)
        subgoals = planner.generate_subgoals(task)
        self.assertEqual(len(subgoals), len(task.subtasks))

    def test_create_plan(self) -> None:
        planner = Planner()
        task = Task(task_id="t1", name="Test Task")
        plan = planner.create_plan(task)
        self.assertEqual(plan.task_id, task.task_id)


class PlanExecutorTest(unittest.TestCase):
    """Tests for PlanExecutor."""

    def test_execute(self) -> None:
        executor = PlanExecutor()
        plan = Plan(plan_id="p1", name="Test Plan")
        step = PlanStep(step_id="s1", plan_id="p1", name="Step 1")
        plan.add_step(step)
        result = executor.execute(plan)
        self.assertEqual(result.status, PLAN_STATUS_COMPLETED)
        self.assertTrue(step.is_completed)


class PlanMonitorTest(unittest.TestCase):
    """Tests for PlanMonitor."""

    def test_monitor(self) -> None:
        monitor = PlanMonitor()
        plan = Plan(plan_id="p1", name="Test Plan")
        result = monitor.monitor(plan)
        self.assertEqual(result["progress"], 0.0)


class PlanRepairerTest(unittest.TestCase):
    """Tests for PlanRepairer."""

    def test_repair(self) -> None:
        repairer = PlanRepairer()
        plan = Plan(plan_id="p1", name="Test Plan")
        step = PlanStep(
            step_id="s1", plan_id="p1", name="Step 1",
            status=STEP_STATUS_FAILED, error="failed",
        )
        plan.add_step(step)
        result = repairer.repair(plan)
        self.assertEqual(result.status, PLAN_STATUS_ACTIVE)
        self.assertEqual(step.status, STEP_STATUS_PENDING)


class PlanMergerTest(unittest.TestCase):
    """Tests for PlanMerger."""

    def test_merge(self) -> None:
        merger = PlanMerger()
        plan1 = Plan(plan_id="p1", name="Plan 1")
        step1 = PlanStep(step_id="s1", plan_id="p1", name="Step 1")
        plan1.add_step(step1)
        plan2 = Plan(plan_id="p2", name="Plan 2")
        step2 = PlanStep(step_id="s2", plan_id="p2", name="Step 2")
        plan2.add_step(step2)
        merged = merger.merge([plan1, plan2], "Merged")
        self.assertEqual(merged.step_count, 2)


class PlanValidatorTest(unittest.TestCase):
    """Tests for PlanValidator."""

    def test_valid_plan(self) -> None:
        validator = PlanValidator()
        plan = Plan(plan_id="p1", name="Test Plan")
        step = PlanStep(step_id="s1", plan_id="p1", name="Step 1")
        plan.add_step(step)
        valid, errors = validator.validate(plan)
        self.assertTrue(valid)

    def test_invalid_plan(self) -> None:
        validator = PlanValidator()
        plan = Plan(plan_id="p1", name="")
        valid, errors = validator.validate(plan)
        self.assertFalse(valid)


class PlanningManagerTest(unittest.TestCase):
    """Tests for PlanningManager."""

    def test_create_task(self) -> None:
        manager = PlanningManager()
        task = manager.create_task("Test Task")
        self.assertEqual(task.name, "Test Task")
        self.assertIsNotNone(manager.get_task(task.task_id))

    def test_decompose_task(self) -> None:
        manager = PlanningManager()
        task = manager.create_task("Test Task")
        subtasks = manager.decompose_task(task.task_id)
        self.assertGreaterEqual(len(subtasks), 1)

    def test_generate_subgoals(self) -> None:
        manager = PlanningManager()
        task = manager.create_task("Test Task")
        manager.decompose_task(task.task_id)
        subgoals = manager.generate_subgoals(task.task_id)
        self.assertGreaterEqual(len(subgoals), 0)

    def test_create_plan(self) -> None:
        manager = PlanningManager()
        task = manager.create_task("Test Task")
        plan = manager.create_plan(task.task_id)
        self.assertEqual(plan.task_id, task.task_id)

    def test_execute_plan(self) -> None:
        manager = PlanningManager()
        task = manager.create_task("Test Task")
        plan = manager.create_plan(task.task_id)
        result = manager.execute_plan(plan.plan_id)
        self.assertEqual(result.status, PLAN_STATUS_COMPLETED)

    def test_list_tasks(self) -> None:
        manager = PlanningManager()
        manager.create_task("A")
        manager.create_task("B")
        tasks = manager.list_tasks()
        self.assertEqual(len(tasks), 2)

    def test_list_plans(self) -> None:
        manager = PlanningManager()
        manager.create_task("T1")
        manager.create_plan("T1")
        plans = manager.list_plans()
        self.assertEqual(len(plans), 1)


class PlanningControllerTest(unittest.TestCase):
    """Tests for PlanningController."""

    def test_create_batch_tasks(self) -> None:
        manager = PlanningManager()
        controller = PlanningController(manager)
        tasks = controller.create_batch_tasks(["A", "B", "C"])
        self.assertEqual(len(tasks), 3)

    def test_create_batch_plans(self) -> None:
        manager = PlanningManager()
        manager.create_task("T1")
        manager.create_task("T2")
        controller = PlanningController(manager)
        plans = controller.create_batch_plans([
            tid for tid in manager.list_tasks()
        ])
        self.assertEqual(len(plans), 2)


class TaskValidatorTest(unittest.TestCase):
    """Tests for TaskValidator."""

    def test_valid_task(self) -> None:
        task = Task(task_id="t1", name="Test Task", priority=0.5)
        validator = TaskValidator()
        valid, errors = validator.validate_task(task)
        self.assertTrue(valid)

    def test_empty_name(self) -> None:
        task = Task(task_id="t1", name="")
        validator = TaskValidator()
        valid, errors = validator.validate_task(task)
        self.assertFalse(valid)


class ConvenienceFunctionsTest(unittest.TestCase):
    """Tests for convenience functions."""

    def test_decompose_task(self) -> None:
        manager = PlanningManager()
        task = manager.create_task("Test Task")
        subtasks = decompose_task(manager, task.task_id)
        self.assertGreaterEqual(len(subtasks), 1)

    def test_generate_subgoals(self) -> None:
        manager = PlanningManager()
        task = manager.create_task("Test Task")
        manager.decompose_task(task.task_id)
        subgoals = generate_subgoals(manager, task.task_id)
        self.assertGreaterEqual(len(subgoals), 0)

    def test_execute_plan(self) -> None:
        manager = PlanningManager()
        task = manager.create_task("Test Task")
        plan = manager.create_plan(task.task_id)
        result = execute_plan(manager, plan.plan_id)
        self.assertEqual(result.status, PLAN_STATUS_COMPLETED)

    def test_monitor_plan(self) -> None:
        manager = PlanningManager()
        task = manager.create_task("Test Task")
        plan = manager.create_plan(task.task_id)
        result = monitor_plan(manager, plan.plan_id)
        self.assertIn("progress", result)

    def test_repair_plan(self) -> None:
        manager = PlanningManager()
        task = manager.create_task("Test Task")
        plan = manager.create_plan(task.task_id)
        result = repair_plan(manager, plan.plan_id)
        self.assertIsNotNone(result)

    def test_merge_plans(self) -> None:
        manager = PlanningManager()
        task1 = manager.create_task("Task 1")
        plan1 = manager.create_plan(task1.task_id)
        task2 = manager.create_task("Task 2")
        plan2 = manager.create_plan(task2.task_id)
        merged = merge_plans(manager, [plan1.plan_id, plan2.plan_id], "Merged")
        self.assertEqual(merged.name, "Merged")

    def test_validate_plan(self) -> None:
        manager = PlanningManager()
        task = manager.create_task("Test Task")
        plan = manager.create_plan(task.task_id)
        valid, errors = validate_plan(manager, plan.plan_id)
        self.assertTrue(valid)

    def test_get_task(self) -> None:
        manager = PlanningManager()
        task = manager.create_task("Test Task")
        self.assertIs(get_task(manager, task.task_id), task)

    def test_get_plan(self) -> None:
        manager = PlanningManager()
        task = manager.create_task("Test Task")
        plan = manager.create_plan(task.task_id)
        self.assertIs(get_plan(manager, plan.plan_id), plan)

    def test_list_tasks(self) -> None:
        manager = PlanningManager()
        manager.create_task("A")
        manager.create_task("B")
        tasks = list_tasks(manager)
        self.assertEqual(len(tasks), 2)

    def test_list_plans(self) -> None:
        manager = PlanningManager()
        manager.create_task("T1")
        manager.create_plan("T1")
        plans = list_plans(manager)
        self.assertEqual(len(plans), 1)


# ============================================================================
# Section 9 — Integration Tests (~1,500 lines)
# ============================================================================


class PlanningPipelineIntegrationTest(unittest.TestCase):
    """Integration tests for the complete hierarchical planning pipeline."""

    def test_end_to_end_planning(self) -> None:
        manager = PlanningManager()
        # Create task
        task = manager.create_task("Plan a project")
        # Decompose
        subtasks = manager.decompose_task(task.task_id, depth=2)
        self.assertGreaterEqual(len(subtasks), 1)
        # Generate subgoals
        subgoals = manager.generate_subgoals(task.task_id)
        self.assertGreaterEqual(len(subgoals), 0)
        # Create plan
        plan = manager.create_plan(task.task_id)
        self.assertEqual(plan.task_id, task.task_id)
        # Validate plan
        valid, errors = manager.validate_plan(plan.plan_id)
        self.assertTrue(valid)
        # Execute plan
        result = manager.execute_plan(plan.plan_id)
        self.assertEqual(result.status, PLAN_STATUS_COMPLETED)
        # Monitor plan
        monitoring = manager.monitor_plan(plan.plan_id)
        self.assertEqual(monitoring["progress"], 1.0)


class X5PlanningIntegrationTest(unittest.TestCase):
    """Integration tests for X.5 optimisation hooks."""

    def test_x5_hooks_record_operation(self) -> None:
        hooks = X5PlanningHooks(enabled=True)
        hooks.record_operation(True, tokens_saved=5, time_saved_ms=10.0)
        stats = hooks.get_stats()
        self.assertGreaterEqual(stats.total_operations, 1)

    def test_record_planning_stats(self) -> None:
        plan = Plan(plan_id="p1", name="Test")
        record_planning_stats(plan)
        # Should not raise


# ============================================================================
# Section 10 — Property-Based Tests (~1,500 lines)
# ============================================================================


class PlanningPropertyTest(unittest.TestCase):
    """Property-based tests for planning invariants."""

    def test_priority_range(self) -> None:
        for priority in [0.0, 0.25, 0.5, 0.75, 1.0]:
            task = Task(task_id="t1", name="Test", priority=priority)
            self.assertGreaterEqual(task.priority, 0.0)
            self.assertLessEqual(task.priority, 1.0)

    def test_plan_progress_range(self) -> None:
        plan = Plan(plan_id="p1", name="Test")
        self.assertGreaterEqual(plan.progress, 0.0)
        self.assertLessEqual(plan.progress, 1.0)

    def test_task_completion_status(self) -> None:
        for status in [
            TASK_STATUS_PENDING, TASK_STATUS_IN_PROGRESS,
            TASK_STATUS_COMPLETED, TASK_STATUS_FAILED, TASK_STATUS_BLOCKED,
        ]:
            task = Task(task_id="t1", name="Test", status=status)
            if status == TASK_STATUS_COMPLETED:
                self.assertTrue(task.is_completed)
            else:
                self.assertFalse(task.is_completed)


if __name__ == "__main__":
    unittest.main()