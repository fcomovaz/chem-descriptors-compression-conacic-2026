"""
Timing utilities for measuring code block execution times.
"""

from __future__ import annotations

import logging
import time
from contextlib import ContextDecorator
from typing import Callable, Optional


class Timer(ContextDecorator):
    """
    A context manager, decorator, and manual timer to measure elapsed time in seconds.

    Usage as a context manager:
        with Timer("Training Model") as timer:
            # Code block to time
            pass
        print(f"Elapsed: {timer.elapsed_time}s")

    Usage as a manual timer:
        timer = Timer("Training Model")
        timer.start()
        # Code block to time
        elapsed = timer.stop()
        print(f"Elapsed: {elapsed}s")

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
        name:
            Name of the block being timed.
        logger_func:
            Optional logging function, such as logger.info or print.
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

    @property
    def elapsed_seconds(self) -> Optional[float]:
        """
        Return elapsed time in seconds.

        This is an alias for elapsed_time.
        """
        return self.elapsed_time

    def start(self) -> "Timer":
        """
        Start or restart the timer.

        Returns
        -------
        Timer
            The current Timer instance.
        """
        self.start_time = time.perf_counter()
        self.end_time = None
        self.elapsed_time = None
        return self

    def stop(self) -> float:
        """
        Stop the timer and return elapsed seconds.

        Returns
        -------
        float
            Elapsed time in seconds.

        Raises
        ------
        RuntimeError
            If stop() is called before start().
        """
        if self.start_time is None:
            raise RuntimeError("Timer.stop() called before Timer.start().")

        self.end_time = time.perf_counter()
        self.elapsed_time = self.end_time - self.start_time

        if self.logger_func:
            self.logger_func(
                f"{self.name} finished in {self.elapsed_time:.4f} seconds."
            )

        return self.elapsed_time

    def __enter__(self) -> "Timer":
        """
        Start the timer when entering a context manager block.
        """
        return self.start()

    def __exit__(self, exc_type, exc_val, exc_tb) -> bool:
        """
        Stop the timer when leaving a context manager block.

        Returns
        -------
        bool
            False to avoid suppressing exceptions.
        """
        self.stop()
        return False

