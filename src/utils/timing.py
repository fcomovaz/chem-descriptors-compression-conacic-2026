"""
Timing utilities for measuring code block execution times.
"""

import time
import logging
from contextlib import ContextDecorator
from typing import Optional, Callable


class Timer(ContextDecorator):
    """
    A context manager and decorator to measure elapsed time in seconds.

    Usage as a context manager:
        with Timer("Training Model") as t:
            # Code block to time
            pass
        print(f"Elapsed: {t.elapsed_time}s")

    Usage as a decorator:
        @Timer("Execution of function")
        def my_func():
            pass
    """

    def __init__(
        self,
        name: str = "Block",
        logger_func: Optional[Callable[[str], None]] = None,
    ):
        """
        Initialize the Timer.

        Parameters
        ----------
        name : str
            The name of the block being timed (used in logging).
        logger_func : Optional[Callable[[str], None]]
            A logging function (e.g. logger.info or print) to output the timing.
            If None, defaults to logger.info under the 'pipeline.timing' logger.
        """
        self.name = name
        if logger_func is None:
            self.logger_func = logging.getLogger("pipeline.timing").info
        else:
            self.logger_func = logger_func
        self.start_time: Optional[float] = None
        self.end_time: Optional[float] = None
        self.elapsed_time: Optional[float] = None

    def __enter__(self) -> "Timer":
        self.start_time = time.perf_counter()
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> bool:
        self.end_time = time.perf_counter()
        if self.start_time is not None:
            self.elapsed_time = self.end_time - self.start_time
            if self.logger_func:
                self.logger_func(
                    f"{self.name} finished in {self.elapsed_time:.4f} seconds."
                )
        return False  # Do not suppress exceptions
