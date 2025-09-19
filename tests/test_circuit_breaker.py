import threading
import time
from src.langgraph_deep_research.tools import CircuitBreaker, CircuitState


def test_function():
    """A simple test function that succeeds."""
    return "success"


def failing_function():
    """A simple test function that fails."""
    raise Exception("Intentional failure")


def test_concurrent_access():
    """Test that the circuit breaker is thread-safe."""
    cb = CircuitBreaker(failure_threshold=3, timeout=1)

    # Test concurrent successes
    def worker_success():
        try:
            return cb.call(test_function)
        except Exception as e:
            return f"Error: {e}"

    # Test concurrent failures
    def worker_failure():
        try:
            return cb.call(failing_function)
        except Exception as e:
            return f"Error: {e}"

    # Create threads for concurrent successes
    success_threads = []
    for i in range(5):
        t = threading.Thread(target=worker_success)
        success_threads.append(t)
        t.start()

    # Wait for all success threads to complete
    for t in success_threads:
        t.join()

    print(
        f"After concurrent successes - State: {cb.state}, Failure count: {cb.failure_count}"
    )

    # Create threads for concurrent failures
    failure_threads = []
    for i in range(5):
        t = threading.Thread(target=worker_failure)
        failure_threads.append(t)
        t.start()

    # Wait for all failure threads to complete
    for t in failure_threads:
        t.join()

    print(
        f"After concurrent failures - State: {cb.state}, Failure count: {cb.failure_count}"
    )

    # Wait for timeout and test HALF_OPEN state
    time.sleep(1.1)  # Just over the 1 second timeout

    try:
        result = cb.call(test_function)
        print(f"After timeout and success - State: {cb.state}, Result: {result}")
    except Exception as e:
        print(f"After timeout and success - State: {cb.state}, Error: {e}")


if __name__ == "__main__":
    test_concurrent_access()
