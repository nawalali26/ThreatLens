import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


class DataSetManager:
    """Loads, cleans, splits, and prepares one dataset without data leakage."""

    # Drop text columns with too many unique values (URLs, IPs, IDs)
    MAX_CATEGORIES = 20

    def __init__(self, csv_path, target_col, dataset_name, positive_label=None,
                 drop_cols=None, test_size=0.2, random_state=42,
                 sample_n=None, task="binary"):
        if isinstance(csv_path, str):
            self.csv_paths = [csv_path]
        else:
            self.csv_paths = list(csv_path)

        self.target_col = target_col.strip()
        self.dataset_name = dataset_name
        self.positive_label = positive_label
        self.drop_cols = [c.strip() for c in (drop_cols or [])]
        self.test_size = test_size
        self.random_state = random_state
        self.sample_n = sample_n
        self.task = task

        self.df = None
        self.X_train = None
        self.X_test = None
        self.y_train = None
        self.y_test = None

        self.constant_cols = []
        self._cleaned = False
        self._class_labels = None
        self._feature_names = None
        self._cache = {}

    def _reset_results(self):
        """Clear train/test splits and cached processed arrays."""
        self.X_train = None
        self.X_test = None
        self.y_train = None
        self.y_test = None
        self._class_labels = None
        self._feature_names = None
        self._cache = {}

    # load
    def load(self):
        """Read CSV file(s) into self.df and optionally take a stratified sample.

        Returns:
            pandas.DataFrame with the loaded data.
        """
        frames = []
        for path in self.csv_paths:
            part = pd.read_csv(path, low_memory=False)
            part.columns = part.columns.str.strip()  # CIC-IDS has leading spaces
            frames.append(part)
        df = pd.concat(frames, ignore_index=True)

        if self.target_col not in df.columns:
            raise KeyError(
                f"Target column '{self.target_col}' not found. "
                f"Columns: {list(df.columns)}"
            )

        # Remove rows with missing target and repeated header rows
        df = df.dropna(subset=[self.target_col])
        df[self.target_col] = df[self.target_col].astype(str).str.strip()
        df = df[df[self.target_col] != self.target_col]

        # Convert numeric columns stored as text because of '?' or 'Infinity'
        for col in df.columns:
            if col != self.target_col and not pd.api.types.is_numeric_dtype(df[col]):
                as_num = pd.to_numeric(df[col], errors="coerce")
                if as_num.notna().sum() >= 0.9 * df[col].notna().sum():
                    df[col] = as_num

        # Take a stratified subsample for huge files and the percentage is same as class
        if self.sample_n is not None and self.sample_n < len(df):
            n_classes = df[self.target_col].nunique()
            min_count = df[self.target_col].value_counts().min()
            if min_count >= 2 and self.sample_n >= n_classes and (len(df) - self.sample_n) >= n_classes:
                df, _ = train_test_split(
                    df,
                    train_size=self.sample_n,
                    stratify=df[self.target_col],
                    random_state=self.random_state,
                )
            else:
                df = df.sample(n=self.sample_n, random_state=self.random_state)

        self.df = df.reset_index(drop=True)
        self._cleaned = False
        self._reset_results()
        return self.df

    # inspect
    def inspect(self):
        """Summarize dataset shape, missing values, infinities, duplicates, and classes.
        Returns : dict with shape, dtypes, missing, n_inf, n_duplicates, class_counts, class_pct, constant_cols.
        """
        if self.df is None:
            self.load()
        df = self.df

        numbers = df.select_dtypes(include="number")
        n_inf = int(np.isinf(numbers).sum().sum())

        missing = df.isna().sum()
        missing = missing[missing > 0].to_dict()

        counts = df[self.target_col].value_counts()
        pct = (counts / counts.sum() * 100).round(2)

        features = df.drop(columns=[self.target_col])
        constant_cols = [c for c in features.columns if features[c].nunique() <= 1]

        info = {
            "shape": df.shape,
            "dtypes": {c: str(t) for c, t in df.dtypes.items()},
            "missing": missing,
            "n_inf": n_inf,
            "n_duplicates": int(df.duplicated().sum()),
            "class_counts": counts.to_dict(),
            "class_pct": pct.to_dict(),
            "constant_cols": constant_cols,
        }

        print(f"{self.dataset_name}")
        print("Shape             :", info["shape"])
        print("Columns w/ missing:", len(missing))
        print("Infinite values   :", n_inf)
        print("Duplicate rows    :", info["n_duplicates"])
        print("Constant columns  :", len(constant_cols))
        print("Class counts      :", info["class_counts"])
        print("Class percentages :", info["class_pct"])
        return info

    # clean
    def clean(self):
        """Replace +/-inf with NaN and drop drop_cols, duplicates, and constant columns.
        Does nOT impute or scale to prevent data leakage 
        returns a cleaned pandas.DataFrame."""
        if self.df is None:
            self.load()
        if self._cleaned:
            return self.df

        df = self.df.replace([np.inf, -np.inf], np.nan)
        cols_to_drop = [c for c in self.drop_cols if c in df.columns]
        if cols_to_drop:
            df = df.drop(columns=cols_to_drop)
        df = df.drop_duplicates()

        features = df.drop(columns=[self.target_col])
        self.constant_cols = [c for c in features.columns if features[c].nunique() <= 1]
        if self.constant_cols:
            df = df.drop(columns=self.constant_cols)

        self.df = df.reset_index(drop=True)
        self._cleaned = True
        self._reset_results()
        return self.df

    # Target helper
    def _encode_target(self, target_series):
        """Convert target labels into integer class IDs (binary: positive = 1)."""
        labels = target_series.astype(str).str.strip()

        if self.task == "binary":
            if self.positive_label is not None:
                pos = str(self.positive_label).strip()
                if not (labels == pos).any():
                    raise ValueError(
                        f"positive_label {pos!r} not found in target column")
                y = (labels == pos).astype(int).to_numpy()
                neg_labels = sorted(set(labels[labels != pos]))
                neg_name = neg_labels[0] if len(neg_labels) == 1 else "Benign"
                return y, [neg_name, pos]

            # If positive_label is None (e.g. CIC-IDS), treat Benign/Legitimate/0 as 0
            lower = labels.str.lower()
            neg_words = {"benign", "legitimate", "normal", "0", "no", "false"}
            if lower.isin(neg_words).any():
                y = (~lower.isin(neg_words)).astype(int).to_numpy()
                return y, ["Benign", "Malicious"]

            unique = sorted(labels.unique())
            if len(unique) > 2:
                raise ValueError(
                    f"Binary task has {len(unique)} labels {unique}. Set "
                    "positive_label or use task='multiclass'.")
            pos = unique[-1]
            y = (labels == pos).astype(int).to_numpy()
            return y, [unique[0], pos]

        # Multiclass: sort unique labels alphabetically
        unique = sorted(labels.unique())
        mapping = {name: idx for idx, name in enumerate(unique)}
        y = labels.map(mapping).to_numpy()
        return y, unique

    # split
    def split(self):
        """Split cleaned data into stratified train and test sets."""
        if self.df is None:
            self.load()
        if not self._cleaned:
            self.clean()

        y, self._class_labels = self._encode_target(self.df[self.target_col])
        X = self.df.drop(columns=[self.target_col])

        # Drop high cardinality text columns (to overcome overfitting )
        for col in X.select_dtypes(exclude="number").columns:
            if X[col].nunique() > self.MAX_CATEGORIES:
                print(f"Dropping text column '{col}' ({X[col].nunique()} unique values)")
                X = X.drop(columns=[col])

        stratify = y if np.bincount(y).min() >= 2 else None
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=self.test_size, random_state=self.random_state,
            stratify=stratify
        )

        self.X_train = X_train.reset_index(drop=True)
        self.X_test = X_test.reset_index(drop=True)
        self.y_train = y_train
        self.y_test = y_test
        self._cache = {}
        self._feature_names = None

    # preprocess
    def build_preprocessor(self, scale):
        """Create the unfitted ColumnTransformer for the training columns.

        Args:
            scale: whether to standardize numeric features.

        Returns:
            sklearn ColumnTransformer.
        """
        if self.X_train is None:
            raise RuntimeError("Call split() before build_preprocessor().")

        num_cols = self.X_train.select_dtypes(include="number").columns.tolist()
        cat_cols = [c for c in self.X_train.columns if c not in num_cols]

        num_steps = [("imputer", SimpleImputer(strategy="median"))]
        if scale:
            num_steps.append(("scaler", StandardScaler()))

        cat_steps = [
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore",
                                     sparse_output=False)),
        ]

        return ColumnTransformer(
            [("num", Pipeline(num_steps), num_cols),
             ("cat", Pipeline(cat_steps), cat_cols)],
            verbose_feature_names_out=False,
        )

    def get_processed(self, scale):
        """Fit preprocessing on X_train only, transform train and test, cache.

        Args:
            scale: True for LR/KNN/SVC, False for trees.

        Returns:
            Tuple (X_train_p, X_test_p, y_train, y_test).
        """
        if self.X_train is None or self.X_test is None:
            raise RuntimeError("Call split() before get_processed().")

        if scale in self._cache:
            return self._cache[scale]

        preprocessor = self.build_preprocessor(scale)
        X_train_p = preprocessor.fit_transform(self.X_train)
        X_test_p = preprocessor.transform(self.X_test)
        self._feature_names = list(preprocessor.get_feature_names_out())

        result = (X_train_p, X_test_p, self.y_train, self.y_test)
        self._cache[scale] = result
        return result

    @property
    def feature_names(self):
        """Column names after one hot encoding."""
        if self._feature_names is None:
            self.get_processed(False)
        return self._feature_names

    @property
    def class_labels(self):
        """Original target label names in encoded order [0, 1,2,...]"""
        return self._class_labels