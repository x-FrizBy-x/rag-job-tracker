"""Job postings: sources, hard filters, deduplication and storage."""

from jobcopilot.jobs.collect import CollectReport, collect_postings, refilter
from jobcopilot.jobs.dedup import DedupConfig
from jobcopilot.jobs.filters import FilterConfig, FilterConfigError, load_filter_config
from jobcopilot.jobs.models import JobPosting, JobRecord, JobStatus
from jobcopilot.jobs.store import InMemoryJobStore, JobStore

__all__ = [
    "CollectReport",
    "DedupConfig",
    "FilterConfig",
    "FilterConfigError",
    "InMemoryJobStore",
    "JobPosting",
    "JobRecord",
    "JobStatus",
    "JobStore",
    "collect_postings",
    "load_filter_config",
    "refilter",
]
