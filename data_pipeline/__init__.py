"""Phase 5 ML dataset generation, feature engineering, labelling & preprocessing package."""

from data_pipeline.action_space import ActionConfig, load_action_space
from data_pipeline.config import load_phase5_configs
from data_pipeline.congestion_labeller import CongestionLabelThresholds, apply_congestion_labels, fit_congestion_thresholds
from data_pipeline.dataset_generator import generate_phase5_datasets
from data_pipeline.dataset_quality import compute_quality_report
from data_pipeline.dataset_registry import register_datasets
from data_pipeline.dataset_splitter import split_by_column, verify_disjoint_scenarios
from data_pipeline.data_cleaner import clean_dataset
from data_pipeline.data_validator import validate_action_outcome_dataset, validate_congestion_dataset
from data_pipeline.feature_engineering import add_causal_interaction_features
from data_pipeline.leakage_detector import audit_no_leakage
from data_pipeline.objective_function import compute_objective_scores
from data_pipeline.pareto_analysis import compute_pareto_mask
from data_pipeline.preprocessing import ClassicalPreprocessor, fit_classical_preprocessor
from data_pipeline.quantum_preprocessing import QuantumAnglePreprocessor, fit_quantum_preprocessor
from data_pipeline.schema import ALL_INPUT_FEATURES, AUXILIARY_FEATURES, CONGESTION_CLASSES, PRIMARY_QML_FEATURES

__all__ = [
    "ALL_INPUT_FEATURES",
    "AUXILIARY_FEATURES",
    "ActionConfig",
    "CONGESTION_CLASSES",
    "ClassicalPreprocessor",
    "CongestionLabelThresholds",
    "PRIMARY_QML_FEATURES",
    "QuantumAnglePreprocessor",
    "add_causal_interaction_features",
    "apply_congestion_labels",
    "audit_no_leakage",
    "clean_dataset",
    "compute_objective_scores",
    "compute_pareto_mask",
    "compute_quality_report",
    "fit_classical_preprocessor",
    "fit_congestion_thresholds",
    "fit_quantum_preprocessor",
    "generate_phase5_datasets",
    "load_action_space",
    "load_phase5_configs",
    "register_datasets",
    "split_by_column",
    "validate_action_outcome_dataset",
    "validate_congestion_dataset",
    "verify_disjoint_scenarios",
]
