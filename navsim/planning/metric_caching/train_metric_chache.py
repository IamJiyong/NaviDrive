# Import-path shim (module name kept, typo included): train_cache_processor imports this path, and
# pickled train metric caches resolve MetricCache here.
from navsim.planning.metric_caching.train_metric_cache import MetricCache

__all__ = ["MetricCache"]
