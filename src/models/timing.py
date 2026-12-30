"""Keep the native profiler optional for CPU-only inference."""

try:
    from dztimer import Timing
except ModuleNotFoundError as error:
    if error.name != "dztimer":
        raise

    class Timing:
        """No-op sections for environments without the profiling extension."""

        def __getitem__(self, index):
            return self

        def start(self, name):
            pass

        def stop(self):
            pass

        def print(self, **kwargs):
            pass
