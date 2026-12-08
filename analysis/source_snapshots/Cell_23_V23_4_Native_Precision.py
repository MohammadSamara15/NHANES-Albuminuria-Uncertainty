
# ============================================================
# Cell 23 — SHAP Explainability and Uncertainty Analysis
# Version 23.4
# Tree Path Dependent SHAP + Permutation Sensitivity
# ============================================================

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import shap
import sklearn
import joblib
import json
import hashlib
import time
import gc

from pathlib import Path
from datetime import datetime
from itertools import combinations
from scipy.stats import spearmanr
from sklearn.linear_model import LogisticRegression
from IPython.display import display

# ============================================================
# 1. CONFIGURATION
# ============================================================

VERSION = '23.4'
RANDOM_SEED = 42
RESUME = True

MODEL_IDS = ['M1', 'M2', 'M3', 'M4', 'M5', 'M6']
PRIMARY_MODELS = ['M2', 'M4']

PRIMARY_SCENARIO = 'Unweighted_Calibration'
PRIMARY_ALPHA = 0.10

SCREENING_THRESHOLD = 0.10
CONFIDENCE_THRESHOLD = 0.80

BACKGROUND_SIZE = 100
MAX_DEVELOPMENT_SHAP = 1500
MAX_ASSESSMENT_SHAP = None

TOP_FEATURES = 20
TOP_DEPENDENCE_FEATURES = 6
MIN_GROUP_SIZE = 30

PROBABILITY_TOLERANCE = 1e-4
LOG_ODDS_TOLERANCE = 1e-3

BATCH_SIZE = 250

RUN_PERMUTATION_SENSITIVITY = True
PERMUTATION_SAMPLE_SIZE = 30
PERMUTATION_REPETITIONS = 10
PERMUTATION_SEEDS = [42, 43]

EVALUATIONS = [
    'Unweighted',
    'Survey_Weighted'
]

TREE_ALGORITHMS = [
    'Random_Forest',
    'XGBoost',
    'LightGBM'
]

rng = np.random.default_rng(RANDOM_SEED)

# ============================================================
# 2. DIRECTORIES
# ============================================================

BASE_DIR = Path(
    '/content/drive/MyDrive/NHANES_Research'
)

assert BASE_DIR.exists(), 'Mount Google Drive first.'

PARTITION_DIR = (
    BASE_DIR / '02_Processed_Data'
    / 'Modeling_Partitions'
)

SELECTION_DIR = (
    BASE_DIR / '07_Results'
    / 'Model_Selection'
)

ASSESSMENT_DIR = (
    BASE_DIR / '07_Results'
    / 'Calibration_Assessment'
)

CONFORMAL_DIR = (
    BASE_DIR / '07_Results'
    / 'Conformal_Prediction'
)

REPORT_DIR = (
    BASE_DIR / '07_Results'
    / 'SHAP_Explainability'
)

SHAP_DIR = (
    BASE_DIR / '04_Models'
    / 'SHAP_Artifacts'
)

FIGURE_DIR = (
    BASE_DIR / '08_Figures'
    / 'SHAP_Explainability'
)

CHECKPOINT_DIR = BASE_DIR / '09_Checkpoints'

DIAGNOSTIC_DIR = REPORT_DIR / 'Diagnostics'

SENSITIVITY_DIR = SHAP_DIR / 'Permutation_Sensitivity'

for directory in [
    REPORT_DIR,
    SHAP_DIR,
    FIGURE_DIR,
    CHECKPOINT_DIR,
    DIAGNOSTIC_DIR,
    SENSITIVITY_DIR
]:
    directory.mkdir(parents=True, exist_ok=True)

print('[OK] Project directories verified.')

# ============================================================
# 3. UTILITY FUNCTIONS
# ============================================================

def file_hash(path):

    digest = hashlib.sha256()

    with open(path, 'rb') as f:

        for block in iter(
            lambda: f.read(1024 * 1024), b''
        ):

            digest.update(block)

    return digest.hexdigest()


def load_json(path):

    with open(path) as f:

        return json.load(f)


def save_json(data, path):

    temporary = path.with_suffix('.tmp')

    with open(temporary, 'w') as f:

        json.dump(
            data,
            f,
            indent=4,
            default=str,
            allow_nan=False
        )

    temporary.replace(path)


def save_parquet(frame, path):

    temporary = path.with_suffix('.tmp.parquet')

    frame.to_parquet(
        temporary,
        index=False
    )

    temporary.replace(path)


def save_figure(fig, name):

    fig.tight_layout()

    for extension in ['png', 'pdf']:

        fig.savefig(
            FIGURE_DIR / f'{name}.{extension}',
            dpi=300,
            bbox_inches='tight'
        )

    plt.close(fig)


def weighted_mean(values, weights):

    return np.average(
        np.asarray(values),
        weights=np.asarray(weights),
        axis=0
    )


def safe_spearman(a, b):

    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)

    valid = np.isfinite(a) & np.isfinite(b)

    if valid.sum() < 3:

        return np.nan

    if (
        np.unique(a[valid]).size < 2
        or np.unique(b[valid]).size < 2
    ):

        return np.nan

    return float(
        spearmanr(
            a[valid],
            b[valid]
        ).statistic
    )


def kish_ess(w):

    w = np.asarray(w, dtype=float)

    return float(
        w.sum()**2 / np.sum(w**2)
    )



def prepare_matrix(x, algorithm):

    # Preserve the original numerical precision produced
    # by the frozen preprocessing pipeline.

    if hasattr(x, 'toarray'):
        x = x.toarray()

    x = np.asarray(x)

    assert np.issubdtype(x.dtype, np.number), (
        f'Non-numerical matrix: {x.dtype}'
    )

    assert np.isfinite(x).all(), (
        'Non-finite transformed feature values.'
    )

    return np.ascontiguousarray(x)




def get_weights(frame, evaluation):

    if evaluation == 'Unweighted':

        return np.ones(len(frame), dtype=float)

    w = frame['Analysis_Weight'].to_numpy(
        dtype=float
    )

    assert np.isfinite(w).all()
    assert (w > 0).all()

    return w


def importance_rank(values):

    return pd.Series(values).rank(
        ascending=False,
        method='average'
    ).to_numpy()


# ============================================================
# 4. VERIFY PREVIOUS CHECKPOINTS
# ============================================================

checkpoint17 = load_json(
    CHECKPOINT_DIR / 'Cell_17_Checkpoint.json'
)

checkpoint19 = load_json(
    CHECKPOINT_DIR / 'Cell_19_Checkpoint.json'
)

checkpoint20 = load_json(
    CHECKPOINT_DIR / 'Cell_20_Checkpoint.json'
)

checkpoint22 = load_json(
    CHECKPOINT_DIR / 'Cell_22_Checkpoint.json'
)

for checkpoint in [
    checkpoint17,
    checkpoint19,
    checkpoint20,
    checkpoint22
]:

    assert not checkpoint.get(
        'Temporal_Test_Loaded', False
    )

    assert not checkpoint.get(
        'Temporal_Test_Access_Allowed', False
    )

assert checkpoint22['All_Unit_Tests_Passed']
assert checkpoint22['All_Integrity_Checks_Passed']

assert checkpoint20[
    'All_Calibration_Properties_Passed'
]

registry_path = (
    SELECTION_DIR / 'Selected_Model_Registry.json'
)

protocol_path = (
    SELECTION_DIR / 'Research_Protocol_v17.json'
)

assert file_hash(registry_path) == (
    checkpoint17['Model_Registry_SHA256']
)

assert file_hash(protocol_path) == (
    checkpoint17['Research_Protocol_SHA256']
)

registry = load_json(registry_path)
protocol = load_json(protocol_path)

model_registry = {
    record['Model_ID']: record
    for record in registry['Models']
}

assert set(model_registry) == set(MODEL_IDS)

print('[OK] Previous checkpoints verified.')

# ============================================================
# 5. LOAD PERMITTED DATASETS
# ============================================================

development_path = (
    PARTITION_DIR / 'Development.parquet'
)

assessment_path = (
    PARTITION_DIR / 'Conformal_Calibration.parquet'
)

assessment_prediction_path = (
    ASSESSMENT_DIR
    / 'Assessment_Predictions'
    / 'Cell19_Assessment_Predictions.parquet'
)

conformal_prediction_path = (
    CONFORMAL_DIR
    / 'Conformal_Predictions'
    / 'Cell20_Conformal_Predictions.parquet'
)

assert file_hash(assessment_path) == (
    checkpoint19['Assessment_Data_SHA256']
)

assert file_hash(assessment_prediction_path) == (
    checkpoint19['Assessment_Predictions_SHA256']
)

assert file_hash(conformal_prediction_path) == (
    checkpoint20['Conformal_Predictions_SHA256']
)

development = pd.read_parquet(
    development_path
).reset_index(drop=True)

assessment = pd.read_parquet(
    assessment_path
).reset_index(drop=True)

assessment_predictions = pd.read_parquet(
    assessment_prediction_path
)

conformal_predictions = pd.read_parquet(
    conformal_prediction_path
)

assert len(development) == 5347
assert len(assessment) == 2496

assert set(development['NHANES_Cycle']) == {
    '2015-2016'
}

assert set(assessment['NHANES_Cycle']) == {
    '2017-2020'
}

for frame in [
    development,
    assessment,
    assessment_predictions,
    conformal_predictions
]:

    assert frame['Participant_ID'].is_unique

assert not set(
    development['Participant_ID']
).intersection(
    assessment['Participant_ID']
)

assessment_predictions = (
    assessment_predictions
    .set_index('Participant_ID')
    .loc[assessment['Participant_ID']]
    .reset_index()
)

conformal_predictions = (
    conformal_predictions
    .set_index('Participant_ID')
    .loc[assessment['Participant_ID']]
    .reset_index()
)

for predictions in [
    assessment_predictions,
    conformal_predictions
]:

    np.testing.assert_array_equal(
        assessment['Albuminuria'].to_numpy(),
        predictions['Albuminuria'].to_numpy()
    )

development['Analysis_Weight'] = (
    development['MEC_Weight'].astype(float)
)

assessment['Analysis_Weight'] = (
    assessment_predictions[
        'Partition_Adjusted_Weight'
    ].astype(float)
)

print('[OK] Development:', len(development))
print('[OK] Assessment:', len(assessment))

# ============================================================
# 6. FROZEN LABORATORY CORRECTIONS
# ============================================================

assessment_adjusted = assessment.copy()

correction_specs = protocol[
    'Laboratory_Harmonization'
][
    '2017_2020_Correction_Specification'
]['Corrections']

for variable, specification in correction_specs.items():

    x = pd.to_numeric(
        assessment_adjusted[variable],
        errors='coerce'
    )

    slope = float(specification['Slope'])
    intercept = float(specification['Intercept'])

    method = str(
        specification['Method']
    ).lower().strip()

    if method == 'linear':

        corrected = slope*x + intercept

    elif method in [
        'log10',
        'log10_linear',
        'log10_deming'
    ]:

        assert (x.dropna() > 0).all()

        corrected = 10**(
            slope*np.log10(x) + intercept
        )

    else:

        raise ValueError(
            f'Unknown correction: {method}'
        )

    assert corrected.isna().equals(x.isna())

    assert np.isfinite(
        corrected.dropna()
    ).all()

    assert (
        corrected.dropna() >= 0
    ).all()

    assessment_adjusted[variable] = corrected

print('[OK] Frozen M5 corrections reproduced.')

# ============================================================
# 7. FEATURE GROUPS
# ============================================================

feature_sets = load_json(
    BASE_DIR / '07_Results'
    / 'Modeling_Protocol'
    / 'Candidate_Modeling_Feature_Sets.json'
)

FEATURE_GROUPS = {

    'Demographics': {
        'Age',
        'Sex',
        'Education',
        'Poverty_Income_Ratio'
    },

    'Anthropometrics': {
        'BMI',
        'Waist_Circumference'
    },

    'Behavioral': {
        'Smoking_Status'
    },

    'Healthcare_Access': {
        'Health_Insurance',
        'Routine_Healthcare'
    },

    'Clinical_History': {
        'Diabetes_Status',
        'Hypertension_History',
        'Heart_Failure',
        'Coronary_Heart_Disease',
        'Angina',
        'Heart_Attack',
        'Stroke'
    },

    'Basic_Laboratory': (
        set(feature_sets['Set_B'])
        - set(feature_sets['Set_A'])
    ),

    'Extended_Laboratory': (
        set(feature_sets['Set_C'])
        - set(feature_sets['Set_B'])
    )
}

CATEGORICAL_FEATURES = {
    'Sex',
    'Education',
    'Diabetes_Status',
    'Hypertension_History',
    'Heart_Failure',
    'Coronary_Heart_Disease',
    'Angina',
    'Heart_Attack',
    'Stroke',
    'Health_Insurance',
    'Routine_Healthcare',
    'Smoking_Status'
}


def feature_group(feature):

    for group, features in FEATURE_GROUPS.items():

        if feature in features:

            return group

    return 'Other'


# ============================================================
# 8. DETERMINISTIC SHAP SAMPLES
# ============================================================

def sample_indices(n, maximum):

    if maximum is None or maximum >= n:

        return np.arange(n)

    return np.sort(
        rng.choice(
            n,
            size=maximum,
            replace=False
        )
    )


dev_indices = sample_indices(
    len(development),
    MAX_DEVELOPMENT_SHAP
)

assessment_indices = sample_indices(
    len(assessment),
    MAX_ASSESSMENT_SHAP
)

background_indices = sample_indices(
    len(development),
    BACKGROUND_SIZE
)

development_sample = development.iloc[
    dev_indices
].reset_index(drop=True)

assessment_sample = assessment.iloc[
    assessment_indices
].reset_index(drop=True)

assessment_adjusted_sample = assessment_adjusted.iloc[
    assessment_indices
].reset_index(drop=True)

sensitivity_rng = np.random.default_rng(
    RANDOM_SEED + 100
)

sensitivity_indices = np.sort(

    sensitivity_rng.choice(

        len(assessment_sample),

        size=min(
            PERMUTATION_SAMPLE_SIZE,
            len(assessment_sample)
        ),

        replace=False
    )
)

sample_registry = pd.concat([

    pd.DataFrame({

        'Participant_ID':
            development_sample['Participant_ID'],

        'Sample': 'Development_SHAP'
    }),

    pd.DataFrame({

        'Participant_ID':
            assessment_sample['Participant_ID'],

        'Sample': 'Assessment_SHAP'
    }),

    pd.DataFrame({

        'Participant_ID':
            development.iloc[
                background_indices
            ]['Participant_ID'].to_numpy(),

        'Sample': 'Linear_Permutation_Background'
    }),

    pd.DataFrame({

        'Participant_ID':
            assessment_sample.iloc[
                sensitivity_indices
            ]['Participant_ID'].to_numpy(),

        'Sample': 'Permutation_Sensitivity'
    })

], ignore_index=True)

sample_registry.to_csv(
    REPORT_DIR / 'Cell23_Sample_Registry.csv',
    index=False
)

print('[OK] Development SHAP:', len(dev_indices))
print('[OK] Assessment SHAP:', len(assessment_indices))
print('[OK] Permutation sample:', len(sensitivity_indices))

# ============================================================
# 9. EXPLANATION SIGNATURE
# ============================================================

signature = {

    'Version': VERSION,

    'Registry_SHA256':
        file_hash(registry_path),

    'Protocol_SHA256':
        file_hash(protocol_path),

    'Development_SHA256':
        file_hash(development_path),

    'Assessment_SHA256':
        file_hash(assessment_path),

    'Assessment_Predictions_SHA256':
        file_hash(assessment_prediction_path),

    'Conformal_Predictions_SHA256':
        file_hash(conformal_prediction_path),

    'Random_Seed': RANDOM_SEED,

    'Development_Indices':
        dev_indices.tolist(),

    'Assessment_Indices':
        assessment_indices.tolist(),

    'Background_Indices':
        background_indices.tolist(),

    'Sensitivity_Indices':
        sensitivity_indices.tolist(),

    'SHAP_Version': shap.__version__,

    'Sklearn_Version': sklearn.__version__,

    'NumPy_Version': np.__version__,

    'Explanation_Method':
        'Tree_Path_Dependent_Raw_or_Linear_v4_Native',

    'Tree_Background':
        'Frozen_Model_Training_Path_Statistics',

    'Tree_Input_Dtype': 'Native_Preprocessor_Dtype',

    'Linear_Input_Dtype': 'Native_Preprocessor_Dtype',

    'Probability_Tolerance':
        PROBABILITY_TOLERANCE,

    'Log_Odds_Tolerance':
        LOG_ODDS_TOLERANCE,

    'Aggregation':
        'Signed_Sum_of_Encoded_Feature_SHAP',

    'Permutation_Sensitivity':
        RUN_PERMUTATION_SENSITIVITY,

    'Permutation_Repetitions':
        PERMUTATION_REPETITIONS,

    'Permutation_Seeds':
        PERMUTATION_SEEDS
}

signature_hash = hashlib.sha256(

    json.dumps(
        signature,
        sort_keys=True
    ).encode()

).hexdigest()

save_json(
    signature,
    SHAP_DIR / 'Cell23_Explanation_Signature.json'
)

# ============================================================
# 10. TRANSFORMED FEATURE MAPPING
# ============================================================

def transformed_feature_mapping(
    preprocessor,
    original_features
):

    encoded_names = list(
        preprocessor.get_feature_names_out()
    )

    mapping = []

    sorted_features = sorted(
        original_features,
        key=len,
        reverse=True
    )

    for encoded_name in encoded_names:

        clean_name = encoded_name.split(
            '__', 1
        )[-1]

        matches = [

            feature

            for feature in sorted_features

            if (
                clean_name == feature
                or clean_name.startswith(
                    feature + '_'
                )
            )
        ]

        if not matches:

            raise ValueError(
                f'Unmapped feature: {encoded_name}'
            )

        mapping.append(matches[0])

    assert set(mapping) == set(original_features)

    return encoded_names, mapping


def aggregate_shap(
    values,
    mapping,
    original_features
):

    result = np.zeros((
        values.shape[0],
        len(original_features)
    ))

    for j, feature in enumerate(original_features):

        indices = [

            i for i, name in enumerate(mapping)

            if name == feature
        ]

        result[:, j] = values[
            :, indices
        ].sum(axis=1)

    np.testing.assert_allclose(

        result.sum(axis=1),

        values.sum(axis=1),

        atol=1e-8,

        rtol=1e-8
    )

    return result

# ============================================================
# 11. NORMALIZE SHAP OUTPUT
# ============================================================

def normalize_explanation(
    explanation,
    n_samples,
    n_features
):

    values = np.asarray(
        explanation.values,
        dtype=float
    )

    base = np.asarray(
        explanation.base_values,
        dtype=float
    )

    if values.ndim == 3:

        assert values.shape[-1] == 2

        values = values[:, :, 1]

        if base.ndim == 2:

            base = base[:, 1]

        elif base.ndim == 1 and base.size == 2:

            base = base[1]

    assert values.shape == (
        n_samples,
        n_features
    )

    base = np.asarray(base).reshape(-1)

    if base.size == 1:

        base = np.repeat(
            base[0],
            n_samples
        )

    assert len(base) == n_samples

    assert np.isfinite(values).all()
    assert np.isfinite(base).all()

    return values, base

# ============================================================
# 12. REVISED SHAP EXPLAINER
# ============================================================

def create_explainer(
    estimator,
    algorithm,
    background
):

    # Main revision:
    # Tree path dependent SHAP for all tree models.
    # No external background supplied to TreeExplainer.

    if algorithm in TREE_ALGORITHMS:

        explainer = shap.TreeExplainer(

            estimator,

            feature_perturbation='tree_path_dependent',

            model_output='raw'
        )

        output_scale = (

            'Probability'

            if algorithm == 'Random_Forest'

            else 'Log_Odds'
        )

        method = 'Tree_Path_Dependent_SHAP'

    elif isinstance(
        estimator,
        LogisticRegression
    ):

        masker = shap.maskers.Independent(

            background,

            max_samples=BACKGROUND_SIZE
        )

        explainer = shap.LinearExplainer(

            estimator,

            masker
        )

        output_scale = 'Log_Odds'

        method = 'Linear_SHAP'

    else:

        raise ValueError(
            f'Unsupported algorithm: {algorithm}'
        )

    return explainer, output_scale, method


def model_output(
    estimator,
    algorithm,
    x
):

    if algorithm == 'Random_Forest':

        return estimator.predict_proba(x)[:, 1]

    if algorithm == 'XGBoost':

        return estimator.predict(
            x,
            output_margin=True
        )

    if algorithm == 'LightGBM':

        return estimator.predict(
            x,
            raw_score=True
        )

    if isinstance(
        estimator,
        LogisticRegression
    ):

        return estimator.decision_function(x)

    raise ValueError(algorithm)


def output_tolerance(output_scale):

    return (

        PROBABILITY_TOLERANCE

        if output_scale == 'Probability'

        else LOG_ODDS_TOLERANCE
    )

# ============================================================
# 13. UNIT TESTS
# ============================================================

test_values = np.array([

    [0.1, 0.2, -0.1],

    [0.3, -0.2, 0.4]
])

np.testing.assert_allclose(

    aggregate_shap(
        test_values,
        ['A', 'A', 'B'],
        ['A', 'B']
    ),

    np.array([
        [0.3, -0.1],
        [0.1, 0.4]
    ])
)

assert output_tolerance(
    'Probability'
) == 1e-4

assert output_tolerance(
    'Log_Odds'
) == 1e-3

print('[OK] Unit tests passed.')

# ============================================================
# 14. BATCH SHAP COMPUTATION
# ============================================================

def calculate_shap_batches(
    explainer,
    x,
    model_id,
    partition
):

    value_batches = []
    base_batches = []

    for start in range(0, len(x), BATCH_SIZE):

        stop = min(
            start+BATCH_SIZE,
            len(x)
        )

        batch = x[start:stop]

        if isinstance(
            explainer,
            shap.TreeExplainer
        ):

            explanation = explainer(

                batch,

                check_additivity=False
            )

        else:

            explanation = explainer(batch)

        values, base = normalize_explanation(

            explanation,

            len(batch),

            x.shape[1]
        )

        value_batches.append(values)
        base_batches.append(base)

        print(

            f'  {model_id} | {partition}: '

            f'{stop:,}/{len(x):,}',

            flush=True
        )

    return (

        np.vstack(value_batches),

        np.concatenate(base_batches)
    )

# ============================================================
# 15. ADDITIVITY AUDIT
# ============================================================

def audit_additivity(
    expected_output,
    reconstructed,
    participant_ids,
    model_id,
    partition,
    output_scale,
    method
):

    expected_output = np.asarray(
        expected_output,
        dtype=float
    ).reshape(-1)

    reconstructed = np.asarray(
        reconstructed,
        dtype=float
    ).reshape(-1)

    assert len(expected_output) == len(reconstructed)

    assert np.isfinite(expected_output).all()

    assert np.isfinite(reconstructed).all()

    errors = np.abs(
        expected_output - reconstructed
    )

    tolerance = output_tolerance(
        output_scale
    )

    audit = {

        'Model_ID': model_id,

        'Partition': partition,

        'Method': method,

        'N': len(errors),

        'Output_Scale': output_scale,

        'Mean_Additivity_Error':
            float(errors.mean()),

        'Median_Additivity_Error':
            float(np.median(errors)),

        'P95_Additivity_Error':
            float(np.quantile(errors, 0.95)),

        'P99_Additivity_Error':
            float(np.quantile(errors, 0.99)),

        'Maximum_Additivity_Error':
            float(errors.max()),

        'Cases_Above_Tolerance':
            int((errors > tolerance).sum()),

        'Tolerance': tolerance,

        'Additivity_Passed':
            bool(errors.max() <= tolerance)
    }

    diagnostics = pd.DataFrame({

        'Participant_ID': participant_ids,

        'Expected_Output': expected_output,

        'Reconstructed_Output': reconstructed,

        'Additivity_Error': errors,

        'Tolerance': tolerance,

        'Passed': errors <= tolerance
    })

    diagnostics.to_csv(

        DIAGNOSTIC_DIR
        / f'{model_id}_{partition}_Additivity.csv',

        index=False
    )

    save_json(

        audit,

        DIAGNOSTIC_DIR
        / f'{model_id}_{partition}_Audit.json'
    )

    print(

        f'[AUDIT] {model_id} | {partition} | '

        f'Max error={errors.max():.12e} | '

        f'Passed={audit["Additivity_Passed"]}'
    )

    if not audit['Additivity_Passed']:

        display(
            diagnostics.nlargest(
                10,
                'Additivity_Error'
            )
        )

        raise AssertionError(

            f'{model_id} {partition}: '

            f'Additivity error={errors.max():.12e}; '

            f'tolerance={tolerance}. '

            'Diagnostics saved. No invalid results accepted.'
        )

    return audit, errors

# ============================================================
# 16. EXPLAIN PARTITION
# ============================================================

def explain_partition(
    explainer,
    estimator,
    algorithm,
    preprocessor,
    frame,
    features,
    mapping,
    model_id,
    partition,
    output_scale,
    method
):

    x = prepare_matrix(

        preprocessor.transform(
            frame[features]
        ),

        algorithm
    )

    values, base = calculate_shap_batches(

        explainer,

        x,

        model_id,

        partition
    )

    expected_output = model_output(

        estimator,

        algorithm,

        x
    )

    reconstructed = (
        base + values.sum(axis=1)
    )

    audit, errors = audit_additivity(

        expected_output,

        reconstructed,

        frame['Participant_ID'].to_numpy(),

        model_id,

        partition,

        output_scale,

        method
    )

    grouped_values = aggregate_shap(

        values,

        mapping,

        features
    )

    np.testing.assert_allclose(

        base + grouped_values.sum(axis=1),

        reconstructed,

        atol=1e-8,

        rtol=1e-8
    )

    output = pd.DataFrame(

        grouped_values,

        columns=[
            f'SHAP__{feature}'
            for feature in features
        ]
    )

    output.insert(

        0,

        'Participant_ID',

        frame['Participant_ID'].to_numpy()
    )

    output['Albuminuria'] = (
        frame['Albuminuria'].astype(int).to_numpy()
    )

    output['Base_Value'] = base

    output['Model_Output'] = expected_output

    output['Reconstructed_Output'] = reconstructed

    output['Additivity_Error'] = errors

    output['Output_Scale'] = output_scale

    output['Explanation_Method'] = method

    output['Model_ID'] = model_id

    output['Partition'] = partition

    audit['Original_Features'] = len(features)

    audit['Encoded_Features'] = x.shape[1]

    audit['Input_Dtype'] = str(x.dtype)

    return output, audit

# ============================================================
# 17. COMPUTE MAIN SHAP RESULTS WITH RESUME
# ============================================================

progress_records = []
integrity_records = []
mapping_records = []

for model_id in MODEL_IDS:

    start_time = time.time()

    record = model_registry[model_id]

    features = record['Features']

    algorithm = record['Algorithm']

    model_path = BASE_DIR / record['Model_Path']

    assert file_hash(model_path) == (
        record['Model_SHA256']
    )

    dev_output_path = (
        SHAP_DIR
        / f'{model_id}_Development_SHAP.parquet'
    )

    assessment_output_path = (
        SHAP_DIR
        / f'{model_id}_Assessment_SHAP.parquet'
    )

    metadata_path = (
        SHAP_DIR
        / f'{model_id}_SHAP_Metadata.json'
    )

    print('\n' + '='*70)
    print('Explaining:', model_id, algorithm)

    reusable = False

    if (

        RESUME

        and metadata_path.exists()

        and dev_output_path.exists()

        and assessment_output_path.exists()
    ):

        metadata = load_json(metadata_path)

        reusable = (

            metadata.get('Signature_SHA256')
            == signature_hash

            and metadata.get('Model_SHA256')
            == record['Model_SHA256']

            and metadata.get('Development_SHA256')
            == file_hash(dev_output_path)

            and metadata.get('Assessment_SHA256')
            == file_hash(assessment_output_path)

            and len(
                metadata.get('Additivity_Audits', [])
            ) == 2

            and all(

                a['Additivity_Passed']

                for a in metadata['Additivity_Audits']
            )
        )

    if reusable:

        print('[RESUME] Verified saved SHAP results.')

        integrity_records.extend(
            metadata['Additivity_Audits']
        )

        mapping_records.extend(
            metadata['Feature_Mapping']
        )

        progress_records.append({

            'Model_ID': model_id,

            'Algorithm': algorithm,

            'Status': 'Resumed',

            'Runtime_Minutes': 0
        })

        continue

    pipeline = joblib.load(model_path)

    estimator = pipeline.named_steps['model']

    preprocessor = pipeline[:-1]

    np.testing.assert_array_equal(

        estimator.classes_,

        np.array([0, 1])
    )

    if hasattr(pipeline, 'feature_names_in_'):

        assert list(
            pipeline.feature_names_in_
        ) == features

    encoded_names, mapping = (
        transformed_feature_mapping(
            preprocessor,
            features
        )
    )

    current_mapping = [

        {

            'Model_ID': model_id,

            'Encoded_Feature': encoded_name,

            'Original_Feature': original_feature,

            'Feature_Group':
                feature_group(original_feature)
        }

        for encoded_name, original_feature

        in zip(encoded_names, mapping)
    ]

    background = prepare_matrix(

        preprocessor.transform(

            development.iloc[
                background_indices
            ][features]
        ),

        algorithm
    )

    explainer, output_scale, method = (
        create_explainer(
            estimator,
            algorithm,
            background
        )
    )

    dev_frame = development_sample

    assess_frame = (

        assessment_adjusted_sample

        if record['Measurement_Scenario']
        == 'CDC_Adjusted'

        else assessment_sample
    )

    # Reproduce saved frozen probabilities.

    predicted = pipeline.predict_proba(

        assess_frame[features]

    )[:, 1]

    saved_predicted = assessment_predictions.iloc[
        assessment_indices
    ][
        f'{model_id}__Original'
    ].to_numpy()

    np.testing.assert_allclose(

        predicted,

        saved_predicted,

        atol=1e-8,

        rtol=1e-8
    )

    # Verify input precision does not change predictions.

    for partition_name, current_frame in [

        ('Development', dev_frame),

        ('Assessment', assess_frame)
    ]:

        prepared_x = prepare_matrix(

            preprocessor.transform(
                current_frame[features]
            ),

            algorithm
        )

        original_probability = pipeline.predict_proba(

            current_frame[features]

        )[:, 1]

        prepared_probability = estimator.predict_proba(

            prepared_x

        )[:, 1]

        np.testing.assert_allclose(

            original_probability,

            prepared_probability,

            atol=1e-6,

            rtol=1e-6
        )

    print('[OK] Frozen predictions reproduced.')

    dev_shap, dev_audit = explain_partition(

        explainer,
        estimator,
        algorithm,
        preprocessor,
        dev_frame,
        features,
        mapping,
        model_id,
        'Development',
        output_scale,
        method
    )

    assessment_shap, assessment_audit = explain_partition(

        explainer,
        estimator,
        algorithm,
        preprocessor,
        assess_frame,
        features,
        mapping,
        model_id,
        'Assessment',
        output_scale,
        method
    )

    save_parquet(
        dev_shap,
        dev_output_path
    )

    save_parquet(
        assessment_shap,
        assessment_output_path
    )

    metadata = {

        'Model_ID': model_id,

        'Algorithm': algorithm,

        'Method': method,

        'Signature_SHA256': signature_hash,

        'Model_SHA256': record['Model_SHA256'],

        'Development_SHA256':
            file_hash(dev_output_path),

        'Assessment_SHA256':
            file_hash(assessment_output_path),

        'Output_Scale': output_scale,

        'Additivity_Audits': [
            dev_audit,
            assessment_audit
        ],

        'Feature_Mapping': current_mapping
    }

    save_json(
        metadata,
        metadata_path
    )

    integrity_records.extend([
        dev_audit,
        assessment_audit
    ])

    mapping_records.extend(current_mapping)

    progress_records.append({

        'Model_ID': model_id,

        'Algorithm': algorithm,

        'Status': 'Completed',

        'Runtime_Minutes':
            (time.time()-start_time)/60
    })

    pd.DataFrame(progress_records).to_csv(

        REPORT_DIR / 'Cell23_Progress.csv',

        index=False
    )

    print('[SAVED]', model_id)

    del pipeline
    del estimator
    del preprocessor
    del explainer
    del dev_shap
    del assessment_shap
    del background

    gc.collect()

# ============================================================
# 18. PERMUTATION SHAP SENSITIVITY
# ============================================================

permutation_audits = []
permutation_comparisons = []
permutation_feature_records = []

if RUN_PERMUTATION_SENSITIVITY:

    for model_id in MODEL_IDS:

        record = model_registry[model_id]

        algorithm = record['Algorithm']

        if algorithm not in TREE_ALGORITHMS:

            continue

        print('\n' + '='*70)
        print('Permutation sensitivity:', model_id)

        features = record['Features']

        model_path = BASE_DIR / record['Model_Path']

        assert file_hash(model_path) == (
            record['Model_SHA256']
        )

        pipeline = joblib.load(model_path)

        estimator = pipeline.named_steps['model']

        preprocessor = pipeline[:-1]

        encoded_names, mapping = (
            transformed_feature_mapping(
                preprocessor,
                features
            )
        )

        frame = (

            assessment_adjusted_sample

            if record['Measurement_Scenario']
            == 'CDC_Adjusted'

            else assessment_sample
        )

        sample = frame.iloc[
            sensitivity_indices
        ].reset_index(drop=True)

        x = prepare_matrix(

            preprocessor.transform(
                sample[features]
            ),

            algorithm
        )

        background = prepare_matrix(

            preprocessor.transform(

                development.iloc[
                    background_indices
                ][features]
            ),

            algorithm
        )

        tree_df = pd.read_parquet(

            SHAP_DIR
            / f'{model_id}_Assessment_SHAP.parquet'
        ).iloc[
            sensitivity_indices
        ].reset_index(drop=True)

        np.testing.assert_array_equal(

            tree_df['Participant_ID'],

            sample['Participant_ID']
        )

        tree_values = tree_df[[

            f'SHAP__{feature}'

            for feature in features

        ]].to_numpy()

        tree_importance = np.mean(

            np.abs(tree_values),

            axis=0
        )

        output_scale = tree_df[
            'Output_Scale'
        ].iloc[0]

        def prediction_function(z):

            z = prepare_matrix(
                z,
                algorithm
            )

            return model_output(

                estimator,

                algorithm,

                z
            )

        expected = prediction_function(x)

        np.testing.assert_allclose(

            expected,

            tree_df['Model_Output'].to_numpy(),

            atol=output_tolerance(output_scale),

            rtol=0
        )

        seed_values = {}
        seed_bases = {}

        for seed in PERMUTATION_SEEDS:

            artifact_path = (

                SENSITIVITY_DIR

                / f'{model_id}_Seed_{seed}.parquet'
            )

            meta_path = (

                SENSITIVITY_DIR

                / f'{model_id}_Seed_{seed}.json'
            )

            reusable = False

            if (

                RESUME

                and artifact_path.exists()

                and meta_path.exists()
            ):

                meta = load_json(meta_path)

                reusable = (

                    meta.get('Signature_SHA256')
                    == signature_hash

                    and meta.get('Artifact_SHA256')
                    == file_hash(artifact_path)

                    and meta.get('Audit', {}).get(
                        'Additivity_Passed', False
                    )
                )

            if reusable:

                print(
                    f'[RESUME] {model_id}, seed={seed}'
                )

                permutation_df = pd.read_parquet(
                    artifact_path
                )

                audit = meta['Audit']

                np.testing.assert_array_equal(

                    permutation_df['Participant_ID'],

                    sample['Participant_ID']
                )

                grouped_values = permutation_df[[

                    f'SHAP__{feature}'

                    for feature in features

                ]].to_numpy()

                base = permutation_df[
                    'Base_Value'
                ].to_numpy()

            else:

                masker = shap.maskers.Independent(

                    background,

                    max_samples=BACKGROUND_SIZE
                )

                permutation_explainer = (
                    shap.PermutationExplainer(

                        prediction_function,

                        masker,

                        seed=seed
                    )
                )

                max_evals = (

                    PERMUTATION_REPETITIONS

                    * (2*x.shape[1]+1)
                )

                start_time = time.time()

                explanation = permutation_explainer(

                    x,

                    max_evals=max_evals,

                    batch_size=128
                )

                values, base = normalize_explanation(

                    explanation,

                    len(x),

                    x.shape[1]
                )

                grouped_values = aggregate_shap(

                    values,

                    mapping,

                    features
                )

                reconstructed = (

                    base

                    + grouped_values.sum(axis=1)
                )

                audit, errors = audit_additivity(

                    expected,

                    reconstructed,

                    sample['Participant_ID'].to_numpy(),

                    model_id,

                    f'Permutation_Seed_{seed}',

                    output_scale,

                    'Permutation_SHAP'
                )

                audit['Runtime_Seconds'] = (

                    time.time()-start_time
                )

                audit['Seed'] = seed

                audit['Max_Evals'] = max_evals

                permutation_df = pd.DataFrame(

                    grouped_values,

                    columns=[

                        f'SHAP__{feature}'

                        for feature in features
                    ]
                )

                permutation_df.insert(

                    0,

                    'Participant_ID',

                    sample['Participant_ID'].to_numpy()
                )

                permutation_df['Base_Value'] = base

                permutation_df['Model_Output'] = expected

                permutation_df['Additivity_Error'] = errors

                save_parquet(

                    permutation_df,

                    artifact_path
                )

                save_json(

                    {

                        'Signature_SHA256':
                            signature_hash,

                        'Artifact_SHA256':
                            file_hash(artifact_path),

                        'Audit': audit
                    },

                    meta_path
                )

                del permutation_explainer
                del explanation

            permutation_audits.append(audit)

            seed_values[seed] = grouped_values

            seed_bases[seed] = base

            permutation_importance = np.mean(

                np.abs(grouped_values),

                axis=0
            )

            top_n = min(10, len(features))

            top_tree = set(

                np.argsort(
                    -tree_importance
                )[:top_n]
            )

            top_permutation = set(

                np.argsort(
                    -permutation_importance
                )[:top_n]
            )

            permutation_comparisons.append({

                'Model_ID': model_id,

                'Comparison':
                    'Tree_Path_vs_Permutation',

                'Seed': seed,

                'N': len(sample),

                'Output_Scale': output_scale,

                'Rank_Spearman':

                    safe_spearman(

                        tree_importance,

                        permutation_importance
                    ),

                'Top10_Overlap':

                    len(
                        top_tree & top_permutation
                    ),

                'Top10_Jaccard':

                    len(
                        top_tree & top_permutation
                    )

                    / len(
                        top_tree | top_permutation
                    ),

                'Mean_Absolute_Attribution_Difference':

                    float(
                        np.mean(
                            np.abs(
                                tree_values
                                - grouped_values
                            )
                        )
                    ),

                'Mean_Base_Value_Difference':

                    float(

                        np.mean(base)

                        - tree_df['Base_Value'].mean()
                    )
            })

            tree_ranks = importance_rank(
                tree_importance
            )

            permutation_ranks = importance_rank(
                permutation_importance
            )

            for j, feature in enumerate(features):

                permutation_feature_records.append({

                    'Model_ID': model_id,

                    'Seed': seed,

                    'Feature': feature,

                    'Output_Scale': output_scale,

                    'Tree_Mean_Absolute_SHAP':
                        tree_importance[j],

                    'Permutation_Mean_Absolute_SHAP':
                        permutation_importance[j],

                    'Tree_Rank':
                        tree_ranks[j],

                    'Permutation_Rank':
                        permutation_ranks[j]
                })

        # Repeatability across permutation seeds.

        for seed_a, seed_b in combinations(
            PERMUTATION_SEEDS, 2
        ):

            values_a = seed_values[seed_a]
            values_b = seed_values[seed_b]

            importance_a = np.mean(
                np.abs(values_a),
                axis=0
            )

            importance_b = np.mean(
                np.abs(values_b),
                axis=0
            )

            top_a = set(
                np.argsort(-importance_a)[:10]
            )

            top_b = set(
                np.argsort(-importance_b)[:10]
            )

            permutation_comparisons.append({

                'Model_ID': model_id,

                'Comparison':
                    'Permutation_Seed_Repeatability',

                'Seed':
                    f'{seed_a}_vs_{seed_b}',

                'N': len(sample),

                'Output_Scale': output_scale,

                'Rank_Spearman':

                    safe_spearman(
                        importance_a,
                        importance_b
                    ),

                'Top10_Overlap':
                    len(top_a & top_b),

                'Top10_Jaccard':
                    len(top_a & top_b)
                    / len(top_a | top_b),

                'Mean_Absolute_Attribution_Difference':

                    float(
                        np.mean(
                            np.abs(values_a-values_b)
                        )
                    ),

                'Mean_Base_Value_Difference':

                    float(

                        np.mean(seed_bases[seed_b])

                        - np.mean(seed_bases[seed_a])
                    )
            })

        del pipeline
        del estimator
        del preprocessor

        gc.collect()

permutation_audit_df = pd.DataFrame(
    permutation_audits
)

permutation_comparison_df = pd.DataFrame(
    permutation_comparisons
)

permutation_feature_df = pd.DataFrame(
    permutation_feature_records
)

# ============================================================
# 19. GLOBAL SHAP IMPORTANCE
# ============================================================

global_records = []
group_records = []
shap_cache = {}

for model_id in MODEL_IDS:

    features = model_registry[model_id]['Features']

    for partition in [
        'Development',
        'Assessment'
    ]:

        shap_df = pd.read_parquet(

            SHAP_DIR

            / f'{model_id}_{partition}_SHAP.parquet'
        )

        shap_cache[
            (model_id, partition)
        ] = shap_df

        frame = (

            development_sample

            if partition == 'Development'

            else assessment_sample
        )

        np.testing.assert_array_equal(

            shap_df['Participant_ID'],

            frame['Participant_ID']
        )

        values = shap_df[[

            f'SHAP__{feature}'

            for feature in features

        ]].to_numpy()

        for evaluation in EVALUATIONS:

            w = get_weights(
                frame,
                evaluation
            )

            importance = weighted_mean(
                np.abs(values),
                w
            )

            signed_mean = weighted_mean(
                values,
                w
            )

            total = importance.sum()

            assert total > 0

            ranks = importance_rank(importance)

            for j, feature in enumerate(features):

                global_records.append({

                    'Model_ID': model_id,

                    'Partition': partition,

                    'Evaluation': evaluation,

                    'Feature': feature,

                    'Feature_Group':
                        feature_group(feature),

                    'Output_Scale':
                        shap_df['Output_Scale'].iloc[0],

                    'Method':

                        shap_df[
                            'Explanation_Method'
                        ].iloc[0],

                    'N': len(values),

                    'Kish_ESS': kish_ess(w),

                    'Mean_Absolute_SHAP':
                        importance[j],

                    'Mean_Signed_SHAP':
                        signed_mean[j],

                    'Relative_Importance_Pct':
                        100*importance[j]/total,

                    'Rank': ranks[j]
                })

            groups = sorted(set(

                feature_group(feature)

                for feature in features
            ))

            for group in groups:

                indices = [

                    j

                    for j, feature in enumerate(features)

                    if feature_group(feature) == group
                ]

                group_importance = importance[
                    indices
                ].sum()

                signed_group = values[
                    :, indices
                ].sum(axis=1)

                group_records.append({

                    'Model_ID': model_id,

                    'Partition': partition,

                    'Evaluation': evaluation,

                    'Feature_Group': group,

                    'Features': len(indices),

                    'Sum_Feature_Importance':
                        group_importance,

                    'Mean_Absolute_Group_SHAP':

                        weighted_mean(

                            np.abs(signed_group),

                            w
                        ),

                    'Relative_Contribution_Pct':
                        100*group_importance/total,

                    'Importance_Per_Feature':
                        group_importance/len(indices)
                })

global_df = pd.DataFrame(global_records)

group_df = pd.DataFrame(group_records)

# ============================================================
# 20. TEMPORAL SHAP STABILITY
# ============================================================

temporal_df = global_df.loc[

    global_df['Partition'].eq('Development')

].merge(

    global_df.loc[

        global_df['Partition'].eq('Assessment')
    ],

    on=[

        'Model_ID',

        'Evaluation',

        'Feature',

        'Feature_Group',

        'Output_Scale',

        'Method'
    ],

    suffixes=(
        '_Development',
        '_Assessment'
    ),

    validate='one_to_one'
)

temporal_df['Rank_Change'] = (

    temporal_df['Rank_Assessment']

    - temporal_df['Rank_Development']
)

temporal_df['Absolute_Rank_Change'] = (

    temporal_df['Rank_Change'].abs()
)

temporal_df['Relative_Importance_Change_PP'] = (

    temporal_df['Relative_Importance_Pct_Assessment']

    - temporal_df['Relative_Importance_Pct_Development']
)

stability_records = []

for keys, subset in temporal_df.groupby([

    'Model_ID',

    'Evaluation'
]):

    model_id, evaluation = keys

    top_dev = set(

        subset.nsmallest(
            10,
            'Rank_Development'
        )['Feature']
    )

    top_assessment = set(

        subset.nsmallest(
            10,
            'Rank_Assessment'
        )['Feature']
    )

    stability_records.append({

        'Model_ID': model_id,

        'Evaluation': evaluation,

        'Features': len(subset),

        'Spearman_Rank_Correlation':

            safe_spearman(

                subset['Rank_Development'],

                subset['Rank_Assessment']
            ),

        'Top10_Overlap':
            len(top_dev & top_assessment),

        'Top10_Jaccard':

            len(top_dev & top_assessment)

            / len(top_dev | top_assessment),

        'Mean_Absolute_Rank_Change':

            subset['Absolute_Rank_Change'].mean(),

        'Maximum_Absolute_Rank_Change':

            subset['Absolute_Rank_Change'].max()
    })

stability_df = pd.DataFrame(
    stability_records
)

# ============================================================
# 21. CROSS-MODEL RANK AGREEMENT
# ============================================================

cross_model_records = []

for model_a, model_b in combinations(
    MODEL_IDS, 2
):

    for evaluation in EVALUATIONS:

        a = global_df.loc[

            global_df['Model_ID'].eq(model_a)

            & global_df['Partition'].eq('Assessment')

            & global_df['Evaluation'].eq(evaluation)
        ]

        b = global_df.loc[

            global_df['Model_ID'].eq(model_b)

            & global_df['Partition'].eq('Assessment')

            & global_df['Evaluation'].eq(evaluation)
        ]

        shared = a.merge(

            b,

            on='Feature',

            suffixes=('_A', '_B')
        )

        cross_model_records.append({

            'Model_A': model_a,

            'Model_B': model_b,

            'Evaluation': evaluation,

            'Shared_Features': len(shared),

            'Spearman_Rank_Correlation':

                safe_spearman(

                    shared['Mean_Absolute_SHAP_A'],

                    shared['Mean_Absolute_SHAP_B']
                )
        })

cross_model_df = pd.DataFrame(
    cross_model_records
)

# ============================================================
# 22. UNCERTAINTY AND SCREENING GROUPS
# ============================================================

grouping_cache = {}


def screening_group(y, referral):

    return np.select(

        [

            (y == 1) & referral,

            (y == 0) & referral,

            (y == 1) & ~referral
        ],

        ['TP', 'FP', 'FN'],

        default='TN'
    )


for model_id in MODEL_IDS:

    record = model_registry[model_id]

    features = record['Features']

    frame = (

        assessment_adjusted_sample.copy()

        if record['Measurement_Scenario']
        == 'CDC_Adjusted'

        else assessment_sample.copy()
    )

    p = assessment_predictions.iloc[
        assessment_indices
    ][
        f'{model_id}__{PRIMARY_SCENARIO}'
    ].to_numpy(dtype=float)

    y = frame['Albuminuria'].astype(int).to_numpy()

    assert np.isfinite(p).all()

    assert ((p >= 0) & (p <= 1)).all()

    frame['Calibrated_Probability'] = p

    frame['Confidence'] = np.maximum(p, 1-p)

    frame['Predictive_Entropy'] = -(

        p*np.log(np.clip(p, 1e-12, 1))

        + (1-p)*np.log(
            np.clip(1-p, 1e-12, 1)
        )
    )

    frame['Missing_Feature_Count'] = (

        frame[features].isna().sum(axis=1)
    )

    frame['Missing_Feature_Proportion'] = (

        frame['Missing_Feature_Count']

        / len(features)
    )

    frame['Probability_Screening_Group'] = (

        screening_group(

            y,

            p >= SCREENING_THRESHOLD
        )
    )

    frame['Confidence_Group'] = np.where(

        frame['Confidence'] >= CONFIDENCE_THRESHOLD,

        'High_Confidence',

        'Lower_Confidence'
    )

    for method in ['Marginal', 'Mondrian']:

        config_id = (

            f'{model_id}__'

            f'{PRIMARY_SCENARIO}__'

            f'{method}__'

            f'A{int(round(PRIMARY_ALPHA*100)):02d}'
        )

        set_column = f'{config_id}__Set_Code'

        codes = conformal_predictions.iloc[
            assessment_indices
        ][set_column].to_numpy()

        assert set(
            np.unique(codes)
        ).issubset({0, 1, 2, 3})

        frame[f'{method}_Set_Code'] = codes

        frame[f'{method}_Uncertainty_Group'] = (

            np.where(

                np.isin(codes, [1, 2]),

                'Singleton',

                'Deferred'
            )
        )

        # Refer positive and deferred participants.

        frame[f'{method}_Screening_Group'] = (

            screening_group(

                y,

                codes != 1
            )
        )

    grouping_cache[model_id] = frame

# ============================================================
# 23. UNCERTAINTY-STRATIFIED SHAP
# ============================================================

stratified_records = []
group_size_records = []
missingness_records = []
entropy_records = []

GROUP_COLUMNS = [

    'Confidence_Group',

    'Marginal_Uncertainty_Group',

    'Mondrian_Uncertainty_Group',

    'Probability_Screening_Group',

    'Marginal_Screening_Group',

    'Mondrian_Screening_Group'
]

for model_id in MODEL_IDS:

    features = model_registry[model_id]['Features']

    frame = grouping_cache[model_id]

    shap_df = shap_cache[
        (model_id, 'Assessment')
    ]

    np.testing.assert_array_equal(

        frame['Participant_ID'],

        shap_df['Participant_ID']
    )

    values = shap_df[[

        f'SHAP__{feature}'

        for feature in features

    ]].to_numpy()

    for grouping in GROUP_COLUMNS:

        for group in sorted(
            frame[grouping].unique()
        ):

            mask = frame[grouping].eq(
                group
            ).to_numpy()

            n = int(mask.sum())

            for evaluation in EVALUATIONS:

                all_weights = get_weights(
                    frame,
                    evaluation
                )

                w = all_weights[mask]

                group_size_records.append({

                    'Model_ID': model_id,

                    'Grouping': grouping,

                    'Group': group,

                    'Evaluation': evaluation,

                    'N': n,

                    'Positive_Cases':

                        int(
                            frame.loc[
                                mask,
                                'Albuminuria'
                            ].sum()
                        ),

                    'Group_Proportion':

                        w.sum()/all_weights.sum(),

                    'Kish_ESS': kish_ess(w),

                    'Adequate_Group_Size':
                        n >= MIN_GROUP_SIZE,

                    'Mean_Predicted_Probability':

                        weighted_mean(

                            frame.loc[
                                mask,
                                'Calibrated_Probability'
                            ],

                            w
                        ),

                    'Mean_Predictive_Entropy':

                        weighted_mean(

                            frame.loc[
                                mask,
                                'Predictive_Entropy'
                            ],

                            w
                        )
                })

                missingness_records.append({

                    'Model_ID': model_id,

                    'Grouping': grouping,

                    'Group': group,

                    'Evaluation': evaluation,

                    'N': n,

                    'Mean_Missing_Features':

                        weighted_mean(

                            frame.loc[
                                mask,
                                'Missing_Feature_Count'
                            ],

                            w
                        ),

                    'Mean_Missing_Proportion':

                        weighted_mean(

                            frame.loc[
                                mask,
                                'Missing_Feature_Proportion'
                            ],

                            w
                        )
                })

                if n < MIN_GROUP_SIZE:

                    continue

                importance = weighted_mean(

                    np.abs(values[mask]),

                    w
                )

                signed = weighted_mean(

                    values[mask],

                    w
                )

                ranks = importance_rank(importance)

                total = importance.sum()

                for j, feature in enumerate(features):

                    stratified_records.append({

                        'Model_ID': model_id,

                        'Grouping': grouping,

                        'Group': group,

                        'Evaluation': evaluation,

                        'N': n,

                        'Kish_ESS': kish_ess(w),

                        'Feature': feature,

                        'Feature_Group':
                            feature_group(feature),

                        'Output_Scale':
                            shap_df['Output_Scale'].iloc[0],

                        'Mean_Absolute_SHAP':
                            importance[j],

                        'Mean_Signed_SHAP':
                            signed[j],

                        'Rank': ranks[j],

                        'Relative_Importance_Pct':

                            100*importance[j]/total

                            if total > 0

                            else np.nan
                    })

    entropy = frame[
        'Predictive_Entropy'
    ].to_numpy()

    for j, feature in enumerate(features):

        entropy_records.append({

            'Model_ID': model_id,

            'Feature': feature,

            'N': len(frame),

            'Evaluation': 'Unweighted',

            'Signed_SHAP_Entropy_Spearman':

                safe_spearman(
                    values[:, j],
                    entropy
                ),

            'Absolute_SHAP_Entropy_Spearman':

                safe_spearman(
                    np.abs(values[:, j]),
                    entropy
                )
        })

stratified_df = pd.DataFrame(
    stratified_records
)

group_sizes_df = pd.DataFrame(
    group_size_records
)

missingness_df = pd.DataFrame(
    missingness_records
)

entropy_df = pd.DataFrame(
    entropy_records
)

# ============================================================
# 24. DEFERRED VS SINGLETON COMPARISONS
# ============================================================

uncertainty_comparison_records = []

for method in ['Marginal', 'Mondrian']:

    subset = stratified_df.loc[

        stratified_df['Grouping'].eq(

            f'{method}_Uncertainty_Group'
        )
    ]

    singleton = subset.loc[
        subset['Group'].eq('Singleton')
    ]

    deferred = subset.loc[
        subset['Group'].eq('Deferred')
    ]

    merged = singleton.merge(

        deferred,

        on=[

            'Model_ID',

            'Evaluation',

            'Feature',

            'Feature_Group',

            'Output_Scale'
        ],

        suffixes=(
            '_Singleton',
            '_Deferred'
        ),

        validate='one_to_one'
    )

    for _, row in merged.iterrows():

        uncertainty_comparison_records.append({

            'Model_ID': row['Model_ID'],

            'Conformal_Method': method,

            'Evaluation': row['Evaluation'],

            'Feature': row['Feature'],

            'Feature_Group': row['Feature_Group'],

            'Output_Scale': row['Output_Scale'],

            'Singleton_N': row['N_Singleton'],

            'Deferred_N': row['N_Deferred'],

            'Singleton_Mean_Absolute_SHAP':

                row['Mean_Absolute_SHAP_Singleton'],

            'Deferred_Mean_Absolute_SHAP':

                row['Mean_Absolute_SHAP_Deferred'],

            'Delta_Absolute_SHAP':

                row['Mean_Absolute_SHAP_Deferred']

                - row['Mean_Absolute_SHAP_Singleton'],

            'Delta_Relative_Importance_PP':

                row['Relative_Importance_Pct_Deferred']

                - row['Relative_Importance_Pct_Singleton']
        })

uncertainty_comparison_df = pd.DataFrame(

    uncertainty_comparison_records,

    columns=[

        'Model_ID',

        'Conformal_Method',

        'Evaluation',

        'Feature',

        'Feature_Group',

        'Output_Scale',

        'Singleton_N',

        'Deferred_N',

        'Singleton_Mean_Absolute_SHAP',

        'Deferred_Mean_Absolute_SHAP',

        'Delta_Absolute_SHAP',

        'Delta_Relative_Importance_PP'
    ]
)

# ============================================================
# 25. FEATURE MISSINGNESS AND DEFERRAL
# ============================================================

feature_missingness_records = []

for model_id in MODEL_IDS:

    frame = grouping_cache[model_id]

    features = model_registry[model_id]['Features']

    for feature in features:

        missing = frame[feature].isna().to_numpy()

        for method in ['Marginal', 'Mondrian']:

            deferred = frame[

                f'{method}_Uncertainty_Group'

            ].eq('Deferred').to_numpy()

            for evaluation in EVALUATIONS:

                w = get_weights(
                    frame,
                    evaluation
                )

                missing_rate = (

                    weighted_mean(

                        deferred[missing],

                        w[missing]
                    )

                    if missing.any()

                    else np.nan
                )

                observed_rate = (

                    weighted_mean(

                        deferred[~missing],

                        w[~missing]
                    )

                    if (~missing).any()

                    else np.nan
                )

                feature_missingness_records.append({

                    'Model_ID': model_id,

                    'Feature': feature,

                    'Conformal_Method': method,

                    'Evaluation': evaluation,

                    'Missing_N':
                        int(missing.sum()),

                    'Observed_N':
                        int((~missing).sum()),

                    'Missingness_Rate':
                        weighted_mean(missing, w),

                    'Deferral_Rate_When_Missing':
                        missing_rate,

                    'Deferral_Rate_When_Observed':
                        observed_rate,

                    'Deferral_Difference':
                        missing_rate-observed_rate,

                    'Adequate_Group_Sizes':

                        bool(

                            missing.sum() >= MIN_GROUP_SIZE

                            and (~missing).sum()
                            >= MIN_GROUP_SIZE
                        )
                })

feature_missingness_df = pd.DataFrame(
    feature_missingness_records
)

# ============================================================
# 26. REPRESENTATIVE LOCAL EXPLANATIONS
# ============================================================

local_records = []
local_case_records = []

for model_id in PRIMARY_MODELS:

    frame = grouping_cache[model_id]

    shap_df = shap_cache[
        (model_id, 'Assessment')
    ]

    features = model_registry[model_id]['Features']

    for grouping in [

        'Probability_Screening_Group',

        'Mondrian_Uncertainty_Group'
    ]:

        for group in sorted(
            frame[grouping].unique()
        ):

            subset = frame.loc[
                frame[grouping].eq(group)
            ]

            if len(subset) < MIN_GROUP_SIZE:

                continue

            median_probability = subset[
                'Calibrated_Probability'
            ].median()

            selected_index = (

                subset['Calibrated_Probability']

                - median_probability

            ).abs().idxmin()

            participant = frame.loc[selected_index]

            explanation = shap_df.loc[selected_index]

            case_id = (

                f'{model_id}__{grouping}__{group}'
            )

            local_case_records.append({

                'Case_ID': case_id,

                'Model_ID': model_id,

                'Grouping': grouping,

                'Group': group,

                'Participant_ID':

                    int(participant['Participant_ID']),

                'Observed_Outcome':

                    int(participant['Albuminuria']),

                'Calibrated_Probability':

                    participant['Calibrated_Probability'],

                'Predictive_Entropy':

                    participant['Predictive_Entropy'],

                'Base_Value':

                    explanation['Base_Value'],

                'Model_Output':

                    explanation['Model_Output'],

                'Output_Scale':

                    explanation['Output_Scale'],

                'Missing_Feature_Count':

                    participant['Missing_Feature_Count']
            })

            for feature in features:

                local_records.append({

                    'Case_ID': case_id,

                    'Model_ID': model_id,

                    'Feature': feature,

                    'Observed_Feature_Value':

                        participant[feature],

                    'Feature_Missing':

                        pd.isna(participant[feature]),

                    'SHAP_Value':

                        explanation[f'SHAP__{feature}'],

                    'Output_Scale':

                        explanation['Output_Scale']
                })

local_cases_df = pd.DataFrame(
    local_case_records
)

local_df = pd.DataFrame(
    local_records
)

# ============================================================
# 27. GLOBAL IMPORTANCE FIGURES
# ============================================================

for model_id in MODEL_IDS:

    subset = global_df.loc[

        global_df['Model_ID'].eq(model_id)

        & global_df['Partition'].eq('Assessment')

        & global_df['Evaluation'].eq('Survey_Weighted')

    ].nlargest(

        TOP_FEATURES,

        'Mean_Absolute_SHAP'

    ).sort_values('Mean_Absolute_SHAP')

    fig, ax = plt.subplots(
        figsize=(10, 8)
    )

    ax.barh(

        subset['Feature'],

        subset['Mean_Absolute_SHAP'],

        color='#2563eb'
    )

    scale = subset['Output_Scale'].iloc[0]

    ax.set_xlabel(
        f'Weighted mean |SHAP| ({scale})'
    )

    ax.set_title(
        f'{model_id}: Global Feature Importance'
    )

    ax.grid(axis='x', alpha=0.2)

    save_figure(

        fig,

        f'23_{model_id}_Global_Importance'
    )

# ============================================================
# 28. SHAP BEESWARM FIGURES
# ============================================================

for model_id in PRIMARY_MODELS:

    features = model_registry[model_id]['Features']

    shap_df = shap_cache[
        (model_id, 'Assessment')
    ]

    frame = grouping_cache[model_id]

    values = shap_df[[

        f'SHAP__{feature}'

        for feature in features

    ]].to_numpy()

    plot_data = frame[
        features
    ].astype(float).copy()

    # Do not treat nominal category codes as
    # continuous feature magnitudes.

    for feature in CATEGORICAL_FEATURES:

        if feature in plot_data.columns:

            plot_data[feature] = np.nan

    explanation = shap.Explanation(

        values=values,

        base_values=shap_df[
            'Base_Value'
        ].to_numpy(),

        data=plot_data.to_numpy(dtype=float),

        feature_names=features
    )

    shap.plots.beeswarm(

        explanation,

        max_display=TOP_FEATURES,

        show=False
    )

    fig = plt.gcf()

    plt.title(

        f'{model_id}: Grouped SHAP Beeswarm\n'

        'Unweighted participant distribution'
    )

    save_figure(

        fig,

        f'23_{model_id}_Beeswarm'
    )

# ============================================================
# 29. SHAP DEPENDENCE FIGURES
# ============================================================

for model_id in PRIMARY_MODELS:

    frame = grouping_cache[model_id]

    shap_df = shap_cache[
        (model_id, 'Assessment')
    ]

    top_features = global_df.loc[

        global_df['Model_ID'].eq(model_id)

        & global_df['Partition'].eq('Assessment')

        & global_df['Evaluation'].eq('Survey_Weighted')

        & ~global_df['Feature'].isin(
            CATEGORICAL_FEATURES
        )

    ].nlargest(

        TOP_DEPENDENCE_FEATURES,

        'Mean_Absolute_SHAP'

    )['Feature'].tolist()

    for feature in top_features:

        x = pd.to_numeric(

            frame[feature],

            errors='coerce'

        ).to_numpy(dtype=float)

        s = shap_df[
            f'SHAP__{feature}'
        ].to_numpy()

        valid = np.isfinite(x) & np.isfinite(s)

        fig, ax = plt.subplots(
            figsize=(8, 6)
        )

        ax.scatter(

            x[valid],

            s[valid],

            s=10,

            alpha=0.30,

            color='#2563eb'
        )

        if np.unique(x[valid]).size >= 5:

            trend = pd.DataFrame({

                'Feature_Value': x[valid],

                'SHAP': s[valid]
            })

            trend['Bin'] = pd.qcut(

                trend['Feature_Value'],

                q=15,

                duplicates='drop'
            )

            medians = trend.groupby(

                'Bin',

                observed=True

            ).agg(

                X=('Feature_Value', 'median'),

                Y=('SHAP', 'median')
            )

            ax.plot(

                medians['X'],

                medians['Y'],

                color='#dc2626',

                linewidth=2,

                label='Unweighted binned median'
            )

            ax.legend()

        ax.axhline(

            0,

            color='black',

            linestyle='--',

            linewidth=1
        )

        ax.set_xlabel(feature)

        scale = shap_df['Output_Scale'].iloc[0]

        ax.set_ylabel(f'SHAP ({scale})')

        ax.set_title(
            f'{model_id}: SHAP Dependence - {feature}'
        )

        ax.grid(alpha=0.2)

        save_figure(

            fig,

            f'23_{model_id}_Dependence_{feature}'
        )

# ============================================================
# 30. TEMPORAL STABILITY FIGURES
# ============================================================

for model_id in PRIMARY_MODELS:

    subset = temporal_df.loc[

        temporal_df['Model_ID'].eq(model_id)

        & temporal_df['Evaluation'].eq(
            'Survey_Weighted'
        )
    ]

    fig, ax = plt.subplots(
        figsize=(8, 8)
    )

    ax.scatter(

        subset['Rank_Development'],

        subset['Rank_Assessment'],

        color='#2563eb',

        alpha=0.75,

        s=45
    )

    maximum = len(subset)+1

    ax.plot(

        [0, maximum],

        [0, maximum],

        linestyle='--',

        color='gray'
    )

    labels = subset.loc[

        (subset['Rank_Development'] <= 5)

        | (subset['Rank_Assessment'] <= 5)

        | (subset['Absolute_Rank_Change'] >= 8)
    ]

    for _, row in labels.iterrows():

        ax.annotate(

            row['Feature'],

            (

                row['Rank_Development'],

                row['Rank_Assessment']
            ),

            fontsize=8,

            xytext=(4, 4),

            textcoords='offset points'
        )

    ax.set_xlabel('Development feature rank')

    ax.set_ylabel('Assessment feature rank')

    ax.set_title(
        f'{model_id}: Temporal SHAP Rank Stability'
    )

    ax.set_xlim(0, maximum)
    ax.set_ylim(0, maximum)

    ax.grid(alpha=0.2)

    save_figure(

        fig,

        f'23_{model_id}_Temporal_Stability'
    )

# ============================================================
# 31. UNCERTAINTY COMPARISON FIGURES
# ============================================================

for model_id in PRIMARY_MODELS:

    for method in ['Marginal', 'Mondrian']:

        subset = uncertainty_comparison_df.loc[

            uncertainty_comparison_df[
                'Model_ID'
            ].eq(model_id)

            & uncertainty_comparison_df[
                'Conformal_Method'
            ].eq(method)

            & uncertainty_comparison_df[
                'Evaluation'
            ].eq('Survey_Weighted')

        ].copy()

        if subset.empty:

            continue

        subset['Absolute_Difference'] = (

            subset['Delta_Absolute_SHAP'].abs()
        )

        subset = subset.nlargest(

            15,

            'Absolute_Difference'

        ).sort_values('Delta_Absolute_SHAP')

        fig, ax = plt.subplots(
            figsize=(10, 8)
        )

        colors = np.where(

            subset['Delta_Absolute_SHAP'] >= 0,

            '#d97706',

            '#2563eb'
        )

        ax.barh(

            subset['Feature'],

            subset['Delta_Absolute_SHAP'],

            color=colors
        )

        ax.axvline(
            0,
            color='black',
            linewidth=1
        )

        scale = subset['Output_Scale'].iloc[0]

        ax.set_xlabel(

            f'Mean |SHAP| difference ({scale})\n'

            'Deferred minus singleton'
        )

        ax.set_title(
            f'{model_id}: {method} Uncertainty Groups'
        )

        ax.grid(axis='x', alpha=0.2)

        save_figure(

            fig,

            f'23_{model_id}_{method}_Uncertainty'
        )

# ============================================================
# 32. FEATURE GROUP CONTRIBUTION FIGURES
# ============================================================

for model_id in PRIMARY_MODELS:

    subset = group_df.loc[

        group_df['Model_ID'].eq(model_id)

        & group_df['Evaluation'].eq('Survey_Weighted')
    ]

    pivot = subset.pivot(

        index='Feature_Group',

        columns='Partition',

        values='Relative_Contribution_Pct'
    )

    pivot = pivot.reindex(

        columns=[
            'Development',
            'Assessment'
        ]
    )

    fig, ax = plt.subplots(
        figsize=(10, 7)
    )

    pivot.plot(

        kind='barh',

        ax=ax,

        color=['#0d9488', '#2563eb']
    )

    ax.set_xlabel(
        'Relative feature-group importance (%)'
    )

    ax.set_title(
        f'{model_id}: Feature Group Contributions'
    )

    ax.grid(axis='x', alpha=0.2)

    save_figure(

        fig,

        f'23_{model_id}_Feature_Groups'
    )

# ============================================================
# 33. LOCAL WATERFALL FIGURES
# ============================================================

for _, case in local_cases_df.iterrows():

    subset = local_df.loc[

        local_df['Case_ID'].eq(case['Case_ID'])
    ]

    explanation = shap.Explanation(

        values=subset['SHAP_Value'].to_numpy(),

        base_values=float(case['Base_Value']),

        feature_names=subset['Feature'].tolist()
    )

    shap.plots.waterfall(

        explanation,

        max_display=12,

        show=False
    )

    fig = plt.gcf()

    plt.title(

        f"{case['Model_ID']}: {case['Group']}\n"

        f"Base-model output: {case['Output_Scale']}"
    )

    save_figure(

        fig,

        f"23_Local_{case['Case_ID']}"
    )

# ============================================================
# 34. PERMUTATION SENSITIVITY FIGURES
# ============================================================

if not permutation_comparison_df.empty:

    subset = permutation_comparison_df.loc[

        permutation_comparison_df[
            'Comparison'
        ].eq('Tree_Path_vs_Permutation')
    ].copy()

    pivot = subset.pivot(

        index='Model_ID',

        columns='Seed',

        values='Rank_Spearman'
    )

    fig, ax = plt.subplots(
        figsize=(9, 6)
    )

    pivot.plot(

        kind='bar',

        ax=ax
    )

    ax.set_ylim(-1, 1.05)

    ax.axhline(
        0,
        color='black',
        linewidth=1
    )

    ax.set_ylabel(
        'Spearman rank correlation'
    )

    ax.set_title(

        'Tree Path Dependent vs Permutation SHAP\n'

        'Matched sensitivity participants'
    )

    ax.grid(axis='y', alpha=0.2)

    save_figure(

        fig,

        '23_Permutation_Method_Agreement'
    )

    repeatability = permutation_comparison_df.loc[

        permutation_comparison_df[
            'Comparison'
        ].eq('Permutation_Seed_Repeatability')
    ]

    if not repeatability.empty:

        fig, ax = plt.subplots(
            figsize=(8, 6)
        )

        ax.bar(

            repeatability['Model_ID'],

            repeatability['Rank_Spearman'],

            color='#0d9488'
        )

        ax.set_ylim(-1, 1.05)

        ax.set_ylabel(
            'Spearman rank correlation'
        )

        ax.set_title(
            'Permutation SHAP Seed Repeatability'
        )

        ax.grid(axis='y', alpha=0.2)

        save_figure(

            fig,

            '23_Permutation_Repeatability'
        )

# ============================================================
# 35. PRIMARY SUMMARY TABLES
# ============================================================

primary_importance_df = (

    global_df.loc[

        global_df['Model_ID'].isin(PRIMARY_MODELS)

        & global_df['Partition'].eq('Assessment')

        & global_df['Evaluation'].eq('Survey_Weighted')
    ]

    .sort_values(['Model_ID', 'Rank'])

    .groupby('Model_ID', group_keys=False)

    .head(15)

    .reset_index(drop=True)
)

primary_stability_df = stability_df.loc[

    stability_df['Model_ID'].isin(PRIMARY_MODELS)

].copy()

missed_positive_df = stratified_df.loc[

    stratified_df['Group'].eq('FN')

    & stratified_df['Grouping'].isin([

        'Probability_Screening_Group',

        'Marginal_Screening_Group',

        'Mondrian_Screening_Group'
    ])

].copy()

primary_uncertainty_df = (

    uncertainty_comparison_df.loc[

        uncertainty_comparison_df[
            'Model_ID'
        ].isin(PRIMARY_MODELS)

        & uncertainty_comparison_df[
            'Evaluation'
        ].eq('Survey_Weighted')

    ].copy()
)

primary_uncertainty_df['Absolute_Difference'] = (

    primary_uncertainty_df[
        'Delta_Absolute_SHAP'
    ].abs()
)

primary_uncertainty_df = (

    primary_uncertainty_df

    .sort_values(

        'Absolute_Difference',

        ascending=False
    )

    .groupby([

        'Model_ID',

        'Conformal_Method'

    ], group_keys=False)

    .head(15)
)

# ============================================================
# 36. METHODOLOGICAL NOTES
# ============================================================

notes = [

    (
        'Numerical precision diagnostic',
        'Cell 23B evaluated 2496 assessment participants '
        'for each of six model scenarios. Native float64 '
        'reproduced all 14976 original probabilities exactly. '
        'Forced float32 conversion caused 23 mismatched '
        'predictions in M4 LightGBM, with maximum absolute '
        'difference approximately 0.006805905. '
        'Native preprocessing precision was therefore retained.'
    ),



    (
        'Version',
        VERSION
    ),

    (
        'Study purpose',
        'Explain frozen model outputs and descriptive '
        'associations with uncertainty and screening.'
    ),

    (
        'Reason for revision',
        'Interventional Tree SHAP failed the predefined '
        'additivity tolerance in M1. Tree path dependent '
        'and permutation methods passed the diagnostic '
        'comparison in Cell 23A.'
    ),

    (
        'Diagnostic evidence',
        'M1 diagnostic sample contained 20 participants. '
        'The maximum errors were approximately 0.001686 '
        'for interventional SHAP, 1.11e-15 for tree path '
        'dependent SHAP, and 1.44e-15 for permutation SHAP.'
    ),

    (
        'Tree SHAP method',
        'Tree path dependent SHAP with raw model output.'
    ),

    (
        'Tree reference distribution',
        'Reference statistics are obtained from frozen '
        'model training paths, not an external '
        '100-participant background sample.'
    ),

    (
        'Linear SHAP method',
        'Independent masker using the fixed development '
        'background sample.'
    ),

    (
        'Permutation sensitivity',
        'Exploratory comparison on matched assessment '
        'participants using the development background.'
    ),

    (
        'Permutation repeatability',
        'Two random seeds with ten permutation cycles '
        'per participant; limited computational '
        'sensitivity analysis, not proof of convergence.'
    ),

    (
        'Different SHAP estimands',
        'Tree path dependent and independent-background '
        'permutation SHAP use different reference '
        'distributions. Differences do not necessarily '
        'indicate errors.'
    ),

    (
        'Permutation masking',
        'Encoded features are masked independently. '
        'Artificial combinations of correlated or '
        'one-hot encoded predictors may occur.'
    ),

    (
        'Development sample',
        f'Simple random sample of {len(dev_indices)} '
        'development participants.'
    ),

    (
        'Assessment sample',
        f'{len(assessment_indices)} participants from '
        'the conformal calibration partition.'
    ),

    (
        'Independent evaluation',
        'Assessment is not independent conformal '
        'coverage evaluation.'
    ),

    (
        'Random Forest output',
        'Positive-class probability.'
    ),

    (
        'Boosting and logistic output',
        'Raw log-odds.'
    ),

    (
        'Input precision',
        'Native preprocessing precision preserved. '
        'No forced numerical precision conversion. '
        'Frozen prediction equivalence verified.'
    ),

    (
        'Probability tolerance',
        str(PROBABILITY_TOLERANCE)
    ),

    (
        'Log-odds tolerance',
        str(LOG_ODDS_TOLERANCE)
    ),

    (
        'Failed additivity',
        'Diagnostics saved and execution stopped. '
        'No residual redistribution or tolerance relaxation.'
    ),

    (
        'Cross-model comparisons',
        'Ranks and relative importance only. '
        'Absolute magnitudes across different output '
        'scales are not directly comparable.'
    ),

    (
        'Calibration',
        'SHAP explains frozen base-model outputs, '
        'not calibrated probabilities directly.'
    ),

    (
        'Uncertainty grouping',
        'Calibrated probabilities and conformal sets '
        'define descriptive participant groups.'
    ),

    (
        'Uncertainty interpretation',
        'Risk-model SHAP group differences do not '
        'directly explain the uncertainty function.'
    ),

    (
        'Categorical aggregation',
        'Signed encoded-feature SHAP values summed '
        'within original predictors. This is grouped '
        'attribution, not a new grouped Shapley game.'
    ),

    (
        'Survey weighting',
        'Survey weights aggregate SHAP values. '
        'Explainers and their reference distributions '
        'are not survey-weighted.'
    ),

    (
        'Development sampling',
        'Equal-probability subsampling of development '
        'participants; weighted summaries are estimates '
        'subject to additional subsampling variability.'
    ),

    (
        'Survey interpretation',
        'Weighted summaries describe participants with '
        'observed UACR; outcome nonresponse and complex '
        'survey uncertainty remain limitations.'
    ),

    (
        'Feature groups',
        'Relative importance uses sums of feature-level '
        'mean absolute SHAP values.'
    ),

    (
        'Temporal stability',
        'Same frozen model and explanation reference '
        'within each model across development and assessment.'
    ),

    (
        'M5',
        'Exploratory frozen laboratory correction '
        'applied to assessment measurements.'
    ),

    (
        'Screening threshold',
        '0.10 is illustrative, not clinically approved.'
    ),

    (
        'Conformal alpha',
        str(PRIMARY_ALPHA)
    ),

    (
        'Confidence threshold',
        '0.80 is an exploratory descriptive grouping.'
    ),

    (
        'Minimum group size',
        str(MIN_GROUP_SIZE)
    ),

    (
        'Local explanations',
        'Representative cases selected near group median '
        'calibrated probability.'
    ),

    (
        'Plot weighting',
        'Global bar charts use weighted aggregation. '
        'Beeswarm and dependence scatterplots are '
        'unweighted descriptive displays.'
    ),

    (
        'Causality',
        'SHAP attributions are not causal effects.'
    ),

    (
        'Statistical inference',
        'Rank correlations and uncertainty-group '
        'comparisons are descriptive.'
    ),

    (
        'Temporal test',
        '2021-2023 data not accessed.'
    )
]

notes_df = pd.DataFrame(

    notes,

    columns=[
        'Item',
        'Specification'
    ]
)

# ============================================================
# 37. FINAL INTEGRITY CHECKS
# ============================================================

integrity_df = pd.DataFrame(
    integrity_records
)

mapping_df = pd.DataFrame(
    mapping_records
)

progress_df = pd.DataFrame(
    progress_records
)

assert len(integrity_df) == 12

assert integrity_df[
    'Additivity_Passed'
].all()

assert len(progress_df) == 6

assert len(stability_df) == 12

assert len(cross_model_df) == 30

assert not global_df.duplicated([

    'Model_ID',

    'Partition',

    'Evaluation',

    'Feature'

]).any()

for _, subset in global_df.groupby([

    'Model_ID',

    'Partition',

    'Evaluation'
]):

    np.testing.assert_allclose(

        subset['Relative_Importance_Pct'].sum(),

        100,

        atol=1e-8
    )

for _, subset in group_df.groupby([

    'Model_ID',

    'Partition',

    'Evaluation'
]):

    np.testing.assert_allclose(

        subset['Relative_Contribution_Pct'].sum(),

        100,

        atol=1e-8
    )

for _, subset in group_sizes_df.groupby([

    'Model_ID',

    'Grouping',

    'Evaluation'
]):

    np.testing.assert_allclose(

        subset['Group_Proportion'].sum(),

        1,

        atol=1e-8
    )

if RUN_PERMUTATION_SENSITIVITY:

    expected_tree_models = sum(

        model_registry[m]['Algorithm']
        in TREE_ALGORITHMS

        for m in MODEL_IDS
    )

    assert len(permutation_audit_df) == (

        expected_tree_models

        * len(PERMUTATION_SEEDS)
    )

    assert permutation_audit_df[
        'Additivity_Passed'
    ].all()

    expected_comparisons = (

        expected_tree_models

        * (

            len(PERMUTATION_SEEDS)

            + len(list(
                combinations(PERMUTATION_SEEDS, 2)
            ))
        )
    )

    assert len(
        permutation_comparison_df
    ) == expected_comparisons

print('[OK] All final integrity checks passed.')

# ============================================================
# 38. SAVE EXCEL AND CSV REPORTS
# ============================================================

reports = {

    'Global_SHAP_Importance':
        global_df,

    'Primary_Feature_Importance':
        primary_importance_df,

    'Feature_Group_Contributions':
        group_df,

    'Temporal_Feature_Stability':
        temporal_df,

    'Temporal_Rank_Summary':
        stability_df,

    'Primary_Rank_Stability':
        primary_stability_df,

    'Cross_Model_Rank_Agreement':
        cross_model_df,

    'Stratified_SHAP':
        stratified_df,

    'Uncertainty_Comparison':
        uncertainty_comparison_df,

    'Primary_Uncertainty':
        primary_uncertainty_df,

    'Missed_Positive_Cases':
        missed_positive_df,

    'Group_Sizes':
        group_sizes_df,

    'Group_Missingness':
        missingness_df,

    'Feature_Missingness':
        feature_missingness_df,

    'SHAP_Entropy_Association':
        entropy_df,

    'Local_Cases':
        local_cases_df,

    'Local_SHAP_Values':
        local_df,

    'Additivity_Audit':
        integrity_df,

    'Encoded_Feature_Mapping':
        mapping_df,

    'Permutation_Audit':
        permutation_audit_df,

    'Permutation_Comparison':
        permutation_comparison_df,

    'Permutation_Feature_Importance':
        permutation_feature_df,

    'Execution_Progress':
        progress_df,

    'Methodological_Notes':
        notes_df
}

report_path = (

    REPORT_DIR

    / '23_SHAP_Explainability.xlsx'
)

temporary_report_path = (

    REPORT_DIR

    / '23_SHAP_Explainability.tmp.xlsx'
)

with pd.ExcelWriter(

    temporary_report_path,

    engine='openpyxl'

) as writer:

    for sheet_name, table in reports.items():

        assert len(sheet_name) <= 31

        table.to_excel(

            writer,

            sheet_name=sheet_name,

            index=False
        )

        table.to_csv(

            REPORT_DIR

            / f'Cell23_{sheet_name}.csv',

            index=False
        )

        print(

            f'[SAVED] {sheet_name}: '

            f'{len(table):,} rows'
        )

temporary_report_path.replace(report_path)

# ============================================================
# 39. SAVE SHAP PROTOCOL
# ============================================================

shap_protocol = {

    'Protocol_Version': VERSION,

    'Created': datetime.now().isoformat(),

    'Models': MODEL_IDS,

    'Primary_Models': PRIMARY_MODELS,

    'Development_Sample_N':
        len(dev_indices),

    'Assessment_Sample_N':
        len(assessment_indices),

    'Background_N':
        len(background_indices),

    'Background_Used_For':

        [
            'Linear_SHAP',
            'Permutation_SHAP'
        ],

    'Random_Seed': RANDOM_SEED,

    'Primary_Probability_Scenario':
        PRIMARY_SCENARIO,

    'Primary_Alpha': PRIMARY_ALPHA,

    'Illustrative_Screening_Threshold':
        SCREENING_THRESHOLD,

    'Confidence_Threshold':
        CONFIDENCE_THRESHOLD,

    'Minimum_Group_Size':
        MIN_GROUP_SIZE,

    'Tree_SHAP_Method':
        'Tree_Path_Dependent_Raw',

    'Tree_Reference_Distribution':
        'Frozen_Model_Training_Path_Statistics',

    'Linear_SHAP_Method':
        'Independent_Background_Linear_SHAP',

    'Tree_Input_Dtype':
        'Native_Preprocessor_Dtype',

    'Probability_Tolerance':
        PROBABILITY_TOLERANCE,

    'Log_Odds_Tolerance':
        LOG_ODDS_TOLERANCE,

    'SHAP_Output_Scales': {

        'Random_Forest':
            'Probability',

        'XGBoost':
            'Log_Odds',

        'LightGBM':
            'Log_Odds',

        'Logistic_Regression':
            'Log_Odds'
    },

    'Permutation_Sensitivity':
        RUN_PERMUTATION_SENSITIVITY,

    'Permutation_Sample_N':
        len(sensitivity_indices),

    'Permutation_Repetitions':
        PERMUTATION_REPETITIONS,

    'Permutation_Seeds':
        PERMUTATION_SEEDS,

    'Permutation_Masking':
        'Independent_Encoded_Features',

    'Permutation_Convergence_Established':
        False,

    'Survey_Weighted_Aggregation':
        True,

    'Base_Model_Explanation':
        True,

    'Calibrated_Model_Directly_Explained':
        False,

    'Uncertainty_Directly_Explained':
        False,

    'Temporal_Test_Access_Allowed':
        False,

    'Signature_SHA256':
        signature_hash
}

shap_protocol_path = (

    REPORT_DIR

    / 'SHAP_Protocol.json'
)

save_json(

    shap_protocol,

    shap_protocol_path
)

# ============================================================
# 40. SAVE FINAL CHECKPOINT
# ============================================================

probability_audit = integrity_df.loc[

    integrity_df['Output_Scale'].eq(
        'Probability'
    )
]

log_odds_audit = integrity_df.loc[

    integrity_df['Output_Scale'].eq(
        'Log_Odds'
    )
]

checkpoint = {

    'Stage':
        'Cell_23_SHAP_Explainability',

    'Version':
        VERSION,

    'Status':
        'Completed_Pending_Review',

    'Execution_Date':
        datetime.now().isoformat(),

    'Models_Explained':
        len(MODEL_IDS),

    'Primary_Models':
        PRIMARY_MODELS,

    'Development_SHAP_N':
        len(dev_indices),

    'Assessment_SHAP_N':
        len(assessment_indices),

    'Background_N':
        len(background_indices),

    'Total_Participant_Model_Explanations':

        len(MODEL_IDS)

        * (

            len(dev_indices)

            + len(assessment_indices)
        ),

    'Global_Importance_Records':
        len(global_df),

    'Temporal_Stability_Records':
        len(temporal_df),

    'Stratified_SHAP_Records':
        len(stratified_df),

    'Local_Cases':
        len(local_cases_df),

    'Excel_Worksheets':
        len(reports),

    'All_Unit_Tests_Passed':
        True,

    'All_Integrity_Checks_Passed':
        True,

    'All_Additivity_Checks_Passed':
        True,

    'Maximum_Additivity_Error':

        float(

            integrity_df[
                'Maximum_Additivity_Error'
            ].max()
        ),

    'Maximum_Probability_Additivity_Error':

        float(

            probability_audit[
                'Maximum_Additivity_Error'
            ].max()
        ),

    'Maximum_Log_Odds_Additivity_Error':

        float(

            log_odds_audit[
                'Maximum_Additivity_Error'
            ].max()
        ),

    'Probability_Tolerance':
        PROBABILITY_TOLERANCE,

    'Log_Odds_Tolerance':
        LOG_ODDS_TOLERANCE,

    'Tree_SHAP_Method':
        'Tree_Path_Dependent_Raw',

    'Permutation_Sensitivity_Performed':
        RUN_PERMUTATION_SENSITIVITY,

    'Permutation_Audits':
        len(permutation_audit_df),

    'All_Permutation_Additivity_Checks_Passed':

        bool(

            permutation_audit_df[
                'Additivity_Passed'
            ].all()
        )

        if RUN_PERMUTATION_SENSITIVITY

        else None,

    'Base_Models_Retrained':
        False,

    'Calibrators_Refitted':
        False,

    'Conformal_Thresholds_Refitted':
        False,

    'Model_Selection_Changed':
        False,

    'Calibration_Selection_Changed':
        False,

    'Temporal_Test_Loaded':
        False,

    'Temporal_Test_Access_Allowed':
        False,

    'Final_Protocol_Locked':
        False,

    'Report_SHA256':
        file_hash(report_path),

    'Protocol_SHA256':
        file_hash(shap_protocol_path),

    'Explanation_Signature_SHA256':
        signature_hash
}

save_json(

    checkpoint,

    CHECKPOINT_DIR

    / 'Cell_23_Checkpoint.json'
)

# ============================================================
# 41. DISPLAY FINAL RESULTS
# ============================================================

print('\n' + '='*75)

print('CELL 23: SHAP EXPLAINABILITY V23.4')

print('='*75)

for key, value in checkpoint.items():

    print(f'{key}: {value}')

print('\nPRIMARY MODEL FEATURE IMPORTANCE')

display(

    primary_importance_df[[

        'Model_ID',

        'Feature',

        'Feature_Group',

        'Mean_Absolute_SHAP',

        'Relative_Importance_Pct',

        'Rank'

    ]].round(6)
)

print('\nTEMPORAL RANK STABILITY')

display(

    primary_stability_df.round(6)
)

print('\nPRIMARY UNCERTAINTY COMPARISONS')

display(

    primary_uncertainty_df[[

        'Model_ID',

        'Conformal_Method',

        'Feature',

        'Singleton_Mean_Absolute_SHAP',

        'Deferred_Mean_Absolute_SHAP',

        'Delta_Absolute_SHAP'

    ]].round(6)
)

print('\nFEATURE GROUP CONTRIBUTIONS')

display(

    group_df.loc[

        group_df['Model_ID'].isin(PRIMARY_MODELS)

        & group_df['Partition'].eq('Assessment')

        & group_df['Evaluation'].eq('Survey_Weighted')

    ].round(6)
)

print('\nMAIN SHAP ADDITIVITY AUDIT')

display(

    integrity_df.round(12)
)

print('\nPERMUTATION SHAP SENSITIVITY')

display(

    permutation_comparison_df.round(6)
)

print('\nPERMUTATION ADDITIVITY AUDIT')

display(

    permutation_audit_df.round(12)
)

print('\nEXECUTION PROGRESS')

display(

    progress_df.round(4)
)

print(f'\n[OK] Excel report:\n{report_path}')

print(f'\n[OK] SHAP artifacts:\n{SHAP_DIR}')

print(f'\n[OK] Figures:\n{FIGURE_DIR}')

print(f'\n[OK] Diagnostics:\n{DIAGNOSTIC_DIR}')

print('\nCell 23 completed successfully.')

print('\nTemporal test remains reserved.')