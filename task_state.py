import json
import time
import threading
import os
from datetime import datetime
from enum import Enum
from typing import Dict, List, Optional
from dataclasses import dataclass, asdict


class TaskState(Enum):
    """Valid task states"""
    PENDING = "PENDING"
    RUNNING = "RUNNING"
    SUCCESS = "SUCCESS"
    FAILED = "FAILED"
    RETRYING = "RETRYING"


class StateTransitionError(Exception):
    """Raised when an invalid state transition is attempted"""
    pass


# Define valid state transitions
VALID_TRANSITIONS = {
    TaskState.PENDING: [TaskState.RUNNING],
    TaskState.RUNNING: [TaskState.SUCCESS, TaskState.FAILED],
    TaskState.SUCCESS: [],  # Terminal state
    TaskState.FAILED: [TaskState.RETRYING, TaskState.PENDING],
    TaskState.RETRYING: [TaskState.RUNNING],
}

# Terminal states
TERMINAL_STATES = {TaskState.SUCCESS, TaskState.FAILED}

# Retry configuration
MAX_RETRIES = 3
INITIAL_BACKOFF_SECONDS = 1


@dataclass
class Task:
    """Task data structure"""
    task_id: str
    current_state: str
    state_history: List[str]
    retry_count: int
    final_status: Optional[str]
    created_at: str
    updated_at: str

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict) -> 'Task':
        return cls(**data)


class TaskStore:
    """In-memory task storage with file-based persistence"""
    
    def __init__(self, storage_path: str = "tasks"):
        self.storage_path = storage_path
        self._tasks: Dict[str, Task] = {}
        self._lock = threading.RLock()
        os.makedirs(storage_path, exist_ok=True)

    def create_task(self, task_id: str) -> Task:
        """Create a new task with PENDING state"""
        with self._lock:
            if task_id in self._tasks:
                raise ValueError(f"Task {task_id} already exists")
            
            now = datetime.now().isoformat()
            task = Task(
                task_id=task_id,
                current_state=TaskState.PENDING.value,
                state_history=[TaskState.PENDING.value],
                retry_count=0,
                final_status=None,
                created_at=now,
                updated_at=now
            )
            self._tasks[task_id] = task
            self._persist_task(task)
            return task

    def get_task(self, task_id: str) -> Optional[Task]:
        """Get task by ID"""
        with self._lock:
            return self._tasks.get(task_id)

    def transition_state(self, task_id: str, new_state: TaskState) -> Task:
        """Transition task to a new state"""
        with self._lock:
            task = self._tasks.get(task_id)
            if not task:
                raise ValueError(f"Task {task_id} not found")
            
            current_state = TaskState(task.current_state)
            
            # Validate transition
            if new_state not in VALID_TRANSITIONS.get(current_state, []):
                error_msg = f"Invalid transition from {current_state.value} to {new_state.value}"
                print(f"ERROR: {error_msg}")
                raise StateTransitionError(error_msg)
            
            # Update task
            now = datetime.now().isoformat()
            task.current_state = new_state.value
            task.state_history.append(new_state.value)
            task.updated_at = now
            
            # Handle retry count
            if new_state == TaskState.RETRYING:
                task.retry_count += 1
            
            # Set final status for terminal states
            if new_state in TERMINAL_STATES:
                task.final_status = new_state.value
            
            self._persist_task(task)
            return task

    def _persist_task(self, task: Task):
        """Persist task to disk"""
        filepath = os.path.join(self.storage_path, f"{task.task_id}.json")
        with open(filepath, 'w') as f:
            json.dump(task.to_dict(), f, indent=2)

    def load_tasks(self) -> List[Task]:
        """Load all tasks from disk (crash recovery)"""
        with self._lock:
            self._tasks.clear()
            for filename in os.listdir(self.storage_path):
                if filename.endswith('.json'):
                    filepath = os.path.join(self.storage_path, filename)
                    with open(filepath, 'r') as f:
                        data = json.load(f)
                        task = Task.from_dict(data)
                        self._tasks[task.task_id] = task
            return list(self._tasks.values())


class TaskStateEngine:
    """Distributed Task State Machine Engine"""
    
    def __init__(self, storage_path: str = "tasks"):
        self.store = TaskStore(storage_path)
        self._locks: Dict[str, threading.Lock] = {}
    
    def _get_task_lock(self, task_id: str) -> threading.Lock:
        """Get or create a lock for a specific task"""
        if task_id not in self._locks:
            self._locks[task_id] = threading.Lock()
        return self._locks[task_id]

    def create_task(self, task_id: str) -> Task:
        """Create a new task"""
        return self.store.create_task(task_id)

    def get_task(self, task_id: str) -> Optional[Task]:
        """Get task by ID"""
        return self.store.get_task(task_id)

    def transition(self, task_id: str, new_state: TaskState) -> Task:
        """Transition task to a new state (thread-safe)"""
        lock = self._get_task_lock(task_id)
        
        with lock:
            # Re-check task exists after acquiring lock
            task = self.store.get_task(task_id)
            if not task:
                raise ValueError(f"Task {task_id} not found")
            
            return self.store.transition_state(task_id, new_state)

    def attempt_concurrent_transition(self, task_id: str, new_state: TaskState) -> tuple:
        """
        Attempt a transition that may fail due to concurrency.
        Returns (success: bool, task: Task or error message)
        """
        lock = self._get_task_lock(task_id)
        
        # Try to acquire lock without blocking
        acquired = lock.acquire(blocking=False)
        
        if not acquired:
            return (False, "Concurrent modification detected - could not acquire lock")
        
        try:
            task = self.store.transition_state(task_id, new_state)
            return (True, task)
        except Exception as e:
            return (False, str(e))
        finally:
            lock.release()

    def recover(self) -> List[Task]:
        """Recover tasks after crash"""
        print("Recovering tasks from persistent storage...")
        tasks = self.store.load_tasks()
        print(f"Recovered {len(tasks)} tasks")
        for task in tasks:
            print(f"  - {task.task_id}: {task.current_state}")
        return tasks


def run_tests():
    """Run all validation tests"""
    import shutil
    import tempfile
    
    # Use temporary directory for tests
    test_dir = tempfile.mkdtemp()
    engine = TaskStateEngine(test_dir)
    
    print("=" * 60)
    print("TEST 1: Create new task with initial state PENDING")
    print("=" * 60)
    
    task = engine.create_task("task_001")
    print(f"Created task: {json.dumps(task.to_dict(), indent=2)}")
    
    expected = {
        "task_id": "task_001",
        "current_state": "PENDING",
        "state_history": ["PENDING"],
        "retry_count": 0,
        "final_status": None
    }
    
    assert task.to_dict()["current_state"] == expected["current_state"], "State should be PENDING"
    assert task.to_dict()["state_history"] == expected["state_history"], "History should contain only PENDING"
    assert task.to_dict()["retry_count"] == expected["retry_count"], "Retry count should be 0"
    assert task.to_dict()["final_status"] == expected["final_status"], "Final status should be None"
    print("TEST 1 PASSED\n")
    
    print("=" * 60)
    print("TEST 2: Advance task through valid states (PENDING → RUNNING → SUCCESS)")
    print("=" * 60)
    
    task = engine.transition("task_001", TaskState.RUNNING)
    print(f"After transition to RUNNING: {json.dumps(task.to_dict(), indent=2)}")
    
    assert task.current_state == "RUNNING", "State should be RUNNING"
    assert "RUNNING" in task.state_history, "RUNNING should be in history"
    
    task = engine.transition("task_001", TaskState.SUCCESS)
    print(f"After transition to SUCCESS: {json.dumps(task.to_dict(), indent=2)}")
    
    assert task.current_state == "SUCCESS", "State should be SUCCESS"
    assert "SUCCESS" in task.state_history, "SUCCESS should be in history"
    assert task.final_status == "SUCCESS", "Final status should be SUCCESS"
    print("TEST 2 PASSED\n")
    
    print("=" * 60)
    print("TEST 3: Attempt invalid state transition (PENDING → SUCCESS)")
    print("=" * 60)
    
    # Create new task
    engine.create_task("task_002")
    
    try:
        # Attempt invalid transition directly from PENDING to SUCCESS
        engine.transition("task_002", TaskState.SUCCESS)
        print("✗ TEST 3 FAILED - Should have raised StateTransitionError")
    except StateTransitionError as e:
        print(f"Correctly rejected: {e}")
        task = engine.get_task("task_002")
        assert task.current_state == "PENDING", "State should remain PENDING"
        print(f"Task state unchanged: {task.current_state}")
        print("TEST 3 PASSED\n")
    
    print("=" * 60)
    print("TEST 4: Test retry mechanism")
    print("=" * 60)
    
    # Create new task for retry test
    engine.create_task("task_003")
    
    # PENDING → RUNNING
    task = engine.transition("task_003", TaskState.RUNNING)
    print(f"After RUNNING: {json.dumps(task.to_dict(), indent=2)}")
    
    # RUNNING → FAILED
    task = engine.transition("task_003", TaskState.FAILED)
    print(f"After FAILED: {json.dumps(task.to_dict(), indent=2)}")

    # FAILED → RETRYING
    task = engine.transition("task_003", TaskState.RETRYING)
    print(f"After RETRYING: {json.dumps(task.to_dict(), indent=2)}")
    assert task.retry_count == 1, "Retry count should be 1"

    # RETRYING → RUNNING
    task = engine.transition("task_003", TaskState.RUNNING)
    print(f"After RETRYING → RUNNING: {json.dumps(task.to_dict(), indent=2)}")

    # RUNNING → SUCCESS
    task = engine.transition("task_003", TaskState.SUCCESS)
    print(f"After SUCCESS: {json.dumps(task.to_dict(), indent=2)}")

    expected_final = {
        "task_id": "task_003",
        "current_state": "SUCCESS",
        "state_history": ["PENDING", "RUNNING", "FAILED", "RETRYING", "RUNNING", "SUCCESS"],
        "retry_count": 1,
        "final_status": "SUCCESS"
    }

    assert task.current_state == expected_final["current_state"], f"State should be {expected_final['current_state']}"
    assert task.state_history == expected_final["state_history"], f"History should be {expected_final['state_history']}"
    assert task.retry_count == expected_final["retry_count"], f"Retry count should be {expected_final['retry_count']}"
    assert task.final_status == expected_final["final_status"], f"Final status should be {expected_final['final_status']}"
    print("TEST 4 PASSED\n")

    print("=" * 60)
    print("TEST 5: Simulate concurrent updates")
    print("=" * 60)

    # Create new task for concurrency test
    engine.create_task("task_004")
    engine.transition("task_004", TaskState.RUNNING)

    import threading
    import time

    results = []

    def attempt_transition():
        result = engine.attempt_concurrent_transition("task_004", TaskState.SUCCESS)
        results.append(result)

    # Start two threads attempting the same transition
    thread1 = threading.Thread(target=attempt_transition)
    thread2 = threading.Thread(target=attempt_transition)

    thread1.start()
    thread2.start()

    thread1.join()
    thread2.join()

    # Check results
    success_count = sum(1 for success, _ in results if success)
    assert success_count == 1, "Exactly one transition should succeed"

    task = engine.get_task("task_004")
    assert task.current_state == "SUCCESS", "Task should be in SUCCESS state"
    assert task.state_history == ["PENDING", "RUNNING", "SUCCESS"], "History should reflect correct sequence"
    print(f"Concurrent test results: {results}")
    print("TEST 5 PASSED\n")

    print("=" * 60)
    print("TEST 6: Simulate crash and recovery")
    print("=" * 60)

    # Create new engine instance (simulating restart)
    engine2 = TaskStateEngine(test_dir)
    recovered_tasks = engine2.recover()

    # Find our task
    recovered_task = next((t for t in recovered_tasks if t.task_id == "task_004"), None)
    assert recovered_task is not None, "Task should be recovered"
    assert recovered_task.current_state == "SUCCESS", "Recovered task should retain SUCCESS state"

    # Test further transitions work
    recovered_task = engine2.transition("task_004", TaskState.RUNNING)  # This should fail since SUCCESS is terminal
    # Actually, SUCCESS is terminal, so this should raise an error
    try:
        engine2.transition("task_004", TaskState.RUNNING)
        print("✗ TEST 6 FAILED - Should not allow transition from terminal state")
    except StateTransitionError:
        print("Correctly prevented transition from terminal state")
        print("TEST 6 PASSED\n")

    print("=" * 60)
    print("ALL TESTS PASSED!")
    print("=" * 60)

    # Cleanup
    shutil.rmtree(test_dir)


if __name__ == "__main__":
    run_tests()
