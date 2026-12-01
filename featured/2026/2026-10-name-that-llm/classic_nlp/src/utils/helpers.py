from datetime import datetime
from pathlib import Path
from sklearn.model_selection import StratifiedKFold, KFold
from typing import Any, Tuple, List, Literal, Optional, Callable
import numpy as np
import pandas as pd
import platform
import random
import subprocess
import sys
import torch

Runtime = Literal["local", "kaggle", "colab"]


def seed_everything(seed: int) -> None:
    """
    Seeds the random number generators.

    Args:
        seed: The seed to set.
    """
    np.random.seed(seed)
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
    print(f"✅ Seed set to {seed}")


def print_with_sep(text, sep="=", n=40):
    print("\n")
    print(sep * n)
    print('\t', text)
    print(sep * n)


def save_predictions(
    oof_preds: dict[str, np.ndarray],
    test_preds: dict[str, np.ndarray],
    preds_directory: str|Path,
) -> None:
    """Save OOF and test predictions using Parquet format, creating directory if needed."""
    preds_directory = Path(preds_directory)

    if not preds_directory.exists():
        print(f"Directory {preds_directory} does not exist. Creating it.")
        preds_directory.mkdir(parents=True, exist_ok=True)
    
    # ------------------------------------------ Save OOF predictions
    for model_name, preds in oof_preds.items():
        oof_path = preds_directory / f"oof_{model_name}.parquet"
        if preds is not None: # and not oof_path.exists():
            pd.DataFrame(preds).to_parquet(oof_path)
        
    # ------------------------------------------ Save Test predictions
    for model_name, preds in test_preds.items():
        test_path = preds_directory / f"test_{model_name}.parquet"
        if preds is not None: # and not test_path.exists():
            pd.DataFrame(preds).to_parquet(test_path)

    print(f"✅ Saved predictions to {preds_directory}")


def load_predictions(
    model_names: list[str] | None = None,
    preds_directory: str|Path = "predictions",
) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray]]:
    """Load OOF and test predictions from disk."""

    preds_directory = Path(preds_directory)
    oof_preds = {}
    test_preds = {}
    
    if model_names is None:
        model_names = []
        if preds_directory.exists():
            for path in preds_directory.glob("oof_*.parquet"):
                name = path.stem[4:]  # remove "oof_"
                if name not in model_names:
                    model_names.append(name)
            for path in preds_directory.glob("test_*.parquet"):
                name = path.stem[5:]  # remove "test_"
                if name not in model_names:
                    model_names.append(name)
        model_names = sorted(model_names)

    for model_name in model_names:
        oof_path = preds_directory / f"oof_{model_name}.parquet"
        test_path = preds_directory / f"test_{model_name}.parquet"
        
        if oof_path.exists():
            oof_preds[model_name] = pd.read_parquet(oof_path).to_numpy()
        else:
            print(f"⚠️ OOF predictions for {model_name} not found at {oof_path}")
            
        if test_path.exists():
            test_preds[model_name] = pd.read_parquet(test_path).to_numpy()
        else:
            print(f"⚠️ Test predictions for {model_name} not found at {test_path}")
            
    print(f"ℹ️ Loaded predictions from {preds_directory}")
    return oof_preds, test_preds


# FIXME
def get_cv_splits(
    X: pd.DataFrame,
    y: pd.Series,
    task_type: str = "classification",
    fn: Optional[Callable] = None,
    n_splits: int = 5,
    group_column: Optional[str] = None,
    shuffle: bool = True,
    random_state: int = 42,
    binned_stratify_continuous: bool = False,
    n_bins: int = 10,
) -> List[Tuple[np.ndarray, np.ndarray]]:
    """
    Generates cross-validation splits for classification or regression.

    Args:
        X: Features DataFrame.
        y: Target Series.
        task_type: "classification" or "regression".
        n_splits: Number of folds.
        shuffle: Whether to shuffle the data.
        random_state: Seed for reproducibility.
        binned_stratify_continuous: If True, uses binned stratification for regression.
        n_bins: Number of bins for continuous stratification.
        fn: Optional scikit-learn splitter class. When provided, it takes precedence
            over the task-specific defaults.
        group_column: Column in X containing group labels for the splitter.

    Returns:
        List of (train_idx, valid_idx) tuples.
    """
    if fn is not None:
        splitter = fn(n_splits=n_splits)
        groups = X[group_column] if group_column is not None else None
        return list(splitter.split(X, y, groups=groups))

    if task_type == "classification":
        splitter = StratifiedKFold(n_splits=n_splits, shuffle=shuffle, random_state=random_state)
        return list(splitter.split(X, y))

    if binned_stratify_continuous:
        # Create discrete quantile bins for regression target stratification
        y_binned = pd.qcut(y, q=n_bins, labels=False, duplicates="drop")
        splitter = StratifiedKFold(n_splits=n_splits, shuffle=shuffle, random_state=random_state)
        return list(splitter.split(X, y_binned))

    splitter = KFold(n_splits=n_splits, shuffle=shuffle, random_state=random_state)
    return list(splitter.split(X))


def save_environment_snapshot(
    filename: str = "env_snapshot",
    snapshot_dir: Path = Path("requirements/snapshots"),
    runtime: Runtime | None = None,
    additional_details: Optional[str] = None,
) -> None:
    """Save the current Python environment's installed packages using uv.

    If runtime is omitted, detect Kaggle or Colab; otherwise use "local".
    The snapshot includes runtime, OS, and Python version metadata.

    Args:
        filename: Name used in the snapshot filename. Defaults to "env_snapshot".
        snapshot_dir: Directory where the snapshot is written.
        runtime: Runtime label, or None to detect it automatically.

    Raises:
        subprocess.CalledProcessError: If ``uv pip freeze`` fails.
        FileNotFoundError: If ``uv`` is not available on PATH.
    """
    if runtime is None:
        if Path("/kaggle/working").exists():
            runtime = "kaggle"
        elif "google.colab" in sys.modules:
            runtime = "colab"
        else:
            runtime = "local"

    snapshot_dir.mkdir(parents=True, exist_ok=True)

    timestamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    python_version = f"py{sys.version_info.major}{sys.version_info.minor}"
    os_name = platform.system().lower()
    additional_details = (
        f"-{additional_details.strip()}"
        if isinstance(additional_details, str) and additional_details.strip()
        else ""
    )
    snapshot_path = snapshot_dir / (
        f"{filename}-{runtime}-{os_name}-{python_version}-{timestamp}"
        f"{additional_details}.txt"
    )

    result = subprocess.run(
        ["uv", "pip", "freeze", "--python", sys.executable],
        check=True,
        capture_output=True,
        text=True,
    )

    metadata = (
        f"# Runtime: {runtime}\n"
        f"# OS: {platform.system()} {platform.release()}\n"
        f"# Python: {platform.python_version()}\n\n"
    )
    snapshot_path.write_text(metadata + result.stdout, encoding="utf-8")
    
    print(f"Saved snapshot to {snapshot_path}")


def get_commit_hash() -> Any:
    """Return the current short Git commit hash, if available."""
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"],
            text=True,
            stderr=subprocess.DEVNULL,
        ).strip()
    except (subprocess.CalledProcessError, FileNotFoundError):
        return None