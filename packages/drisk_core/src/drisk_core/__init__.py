"""drisk-core：训练与服务共用的最小集合，无内部依赖。"""
from .core import MODELS, DATASET_BUILDERS, METRICS, DECISION_POLICIES, GATES, Registry
from .features import FeatureCatalog, add_derived, feature_code_hash, encode_categoricals
from .policy import DecisionPolicy
from .models.bundle import BundleMeta, ModelBundle, current_runtime
from .explain import Explanation, explain_auto, explain_linear

__all__ = [
    "MODELS", "DATASET_BUILDERS", "METRICS", "DECISION_POLICIES", "GATES", "Registry",
    "FeatureCatalog", "add_derived", "feature_code_hash", "encode_categoricals", "DecisionPolicy",
    "BundleMeta", "ModelBundle", "current_runtime", "Explanation", "explain_auto", "explain_linear",
]
