# CLAUDE.md - AI Assistant Guide for livestockwatch

## Project Overview

**livestockwatch** is a Python library for analyzing cattle pupil images to detect and measure Pupillary Light Reflex (PLR). The system uses computer vision (HOG features) and machine learning (SVM classification) to automatically detect pupils in images/videos and calculate various metrics that can be used to assess cattle health, potentially including vitamin A deficiency detection.

- **Author**: amryfitra (amryfitra@gmail.com)
- **License**: none (private/research project)
- **Python Version**: 2.7/3.x compatible
- **Generated with**: PyScaffold 2.5.4

## Repository Structure

```
livestockwatch/
├── livestockwatch/          # Main Python package
│   ├── __init__.py          # Package init with logging setup
│   ├── config.py            # Configuration constants
│   ├── runner.py            # CLI entry points
│   ├── pupil_finder.py      # Core pupil detection logic
│   ├── pupil_classifier.py  # SVM classifier training
│   ├── pupil_analysis.py    # Ellipse fitting & PLR calculations
│   ├── descriptors.py       # HOG feature descriptor
│   ├── data_store.py        # MongoDB data storage
│   ├── gridregion.py        # Grid-based region identification
│   ├── utils.py             # Image processing utilities
│   ├── manualdata_utils.py  # Manual annotation data processing
│   ├── image_formation.py   # Image formation utilities
│   └── skeleton.py          # PyScaffold skeleton
├── tests/                   # Test suite
│   ├── conftest.py          # pytest configuration
│   └── test_skeleton.py     # Example tests
├── notebook/                # Jupyter notebooks for analysis
│   ├── *.ipynb              # Data analysis notebooks
│   └── *.xlsx               # Excel data files
├── dbbackup/                # MongoDB backup data
├── docs/                    # Sphinx documentation
├── log/                     # Log files directory
├── statistics/              # Statistical analysis outputs
├── setup.py                 # Package setup
├── setup.cfg                # Package configuration
├── requirements.txt         # Production dependencies
├── test-requirements.txt    # Test dependencies
└── logging.json             # Logging configuration
```

## Key Components

### Core Modules

| Module | Purpose |
|--------|---------|
| `pupil_finder.py` | Main `PupilFinder` class using sliding window + HOG + SVM for pupil detection |
| `pupil_classifier.py` | `PupilClassifier` for training SVM models with GridSearchCV |
| `pupil_analysis.py` | `EllipseAnalysis` for calculating pupil metrics (area, perimeter, eccentricity, IPR) |
| `data_store.py` | `LivestockStorage` class for MongoDB operations |
| `descriptors.py` | `HogDescriptor` wrapper around scikit-image HOG |
| `gridregion.py` | `GridRegion` for dividing image into numbered regions |
| `utils.py` | Image processing functions (color channels, filters, smoothing) |
| `config.py` | Constants: MongoDB URL, image dimensions, HOG parameters |

### Entry Points (CLI Commands)

Defined in `setup.cfg`:

```bash
# Train HOG+SVM pupil classifier
pupil_hog_trainer -d <dataset_path> -r <result_path> [options]

# Extract pupils from video/images
pupil_extractor -i <input_folder> --svm-path <model_path> [options]

# Process manual annotation data
pupil_manual_extract

# Draw region grids on images
pupil_region_drawer -i <input_folder> [options]
```

## Development Setup

### Install Dependencies

```bash
# Create virtual environment (recommended)
python -m venv venv
source venv/bin/activate  # Linux/Mac
# or: venv\Scripts\activate  # Windows

# Install package in development mode
pip install -e .

# Install test dependencies
pip install -r test-requirements.txt
```

### Required Dependencies

**Production** (`requirements.txt`):
- numpy>=1.10.2
- scipy>=0.16.1
- scikit-learn>=0.17
- scikit-image>=0.11.3
- pandas>=0.17.1

**Additional** (imported but not in requirements):
- opencv-python (cv2)
- pymongo
- pytz
- matplotlib
- IPython
- odo

**Testing** (`test-requirements.txt`):
- pytest
- pytest-cov

## Testing

```bash
# Run tests with coverage
python setup.py test

# Or using pytest directly
pytest tests/ --cov=livestockwatch --cov-report=term-missing -v
```

Test coverage is configured in `setup.cfg` under `[pytest]`.

## Configuration

### Key Constants (`config.py`)

```python
MONGO_URL = "mongodb://localhost:27017"  # MongoDB connection
LOCAL_TIMEZONE = 'Asia/Tokyo'            # Timestamp timezone

# HOG Descriptor defaults
ORIENTATION = 9          # HOG orientations
PPC = 4                  # Pixels per cell
CPB = 1                  # Cells per block
KERNEL_TYPE = "linear"   # SVM kernel

# Image processing
WIN_SIZE = 256           # Sliding window size
IMG_WIDTH = 1280         # Expected image width
IMG_HEIGHT = 960         # Expected image height
BLUR_KERNEL = 15         # Blur kernel size
BLUR_TYPE = "bilateral"  # Blur type
COLOR_CHANNEL = "b_star_hist_equal"  # Default color channel
```

### Logging (`logging.json`)

- Console output: DEBUG level
- File logs: `log/info.log` (DEBUG), `log/errors.log` (ERROR)
- Rotating file handlers with 10MB max size

## Code Conventions

### Style Guidelines

- Follow PEP 8 for Python code
- Use descriptive variable names (especially for scientific computations)
- Type hints are not used (legacy codebase)
- IPython `embed()` is used for interactive debugging

### Common Patterns

1. **Image Processing Pipeline**:
   ```python
   # Standard flow in pupil_finder.py
   image = cv2.imread(path)
   image = rotate_180(image)  # Camera orientation fix
   channel = get_specific_channel(image, channel_type, blur_kernel, blur_type)
   features = descriptor.describe(patch)
   prediction = classifier.predict(features)
   ```

2. **Data Storage Pattern**:
   ```python
   # Results stored in OrderedDict with standardized keys
   dct_result = OrderedDict([
       ("_id", unique_id),
       ("cs_name", capture_session_name),
       ("cattle_id", cattle_id),
       ("area", np.nan),  # Filled after analysis
       ...
   ])
   ```

3. **Savitzky-Golay Smoothing**:
   ```python
   # Applied to time-series pupil measurements
   svg_smoothing(data_series, window_length=27, polyorder=4)
   ```

### Naming Conventions

- `cs_` prefix: Capture session related
- `svg_` prefix: Savitzky-Golay filtered values
- `nopl_`: No polarized light condition
- `pl_`: Polarized light condition
- `_path` suffix: File/directory paths
- `lst_` prefix: List variables
- `dct_` prefix: Dictionary variables

## Data Flow

1. **Training Pipeline**:
   ```
   Dataset (BMP images) → HOG Features → SVM Training → Model (.pkl)
   ```

2. **Detection Pipeline**:
   ```
   Video/Images → Sliding Window → HOG Features → SVM Classification
   → Union Bounding Boxes → Ellipse Fitting → PLR Metrics → MongoDB
   ```

3. **PLR Metrics Calculated**:
   - Pupil area (ellipse area)
   - Pupil perimeter
   - Eccentricity
   - IPR (Isoperimetric Ratio)
   - CA (Constriction Amplitude)
   - Region ID (1-9 grid position)

## Database Schema (MongoDB)

**Collections**:
- `capture_session`: Individual frame analysis results
- `cs1sec`: 1-second mark capture session data
- `cs1secfirstframe`: First detected frame data
- `blood_data`: Blood test results for cattle
- `blood_data_interp`: Interpolated blood data

**Key Fields**:
- `_id`: `{cs_name}_{frametime}`
- `cattle_id`: Unique cattle identifier
- `timestamp`: Capture datetime
- `area`, `svg_area`: Pupil area (raw and smoothed)
- `ca`, `svg_ca`: Constriction amplitude

## Important Notes for AI Assistants

### When Modifying Code

1. **Preserve image orientation handling** - Images are rotated 180 degrees due to camera setup
2. **Maintain MongoDB compatibility** - Data schema is critical for downstream analysis
3. **Keep HOG parameters consistent** - Changes affect model compatibility
4. **Test with actual image data** when possible

### Common Issues

- **OpenCV version differences**: `cv2.findContours` returns different tuple lengths
- **Deprecated sklearn imports**: Some imports use old sklearn module paths
- **Hardcoded paths**: Some scripts have hardcoded absolute paths (e.g., in `runner.py`)

### Areas for Improvement

- Add type hints throughout codebase
- Update deprecated scikit-learn imports
- Add more comprehensive unit tests
- Replace hardcoded paths with configuration
- Update to modern pandas/numpy APIs (e.g., `set_value` is deprecated)

## Build and Distribution

```bash
# Build package
python setup.py sdist bdist_wheel

# Build documentation
python setup.py docs
```

## Related Files

- `.gitignore`: Ignores `hog_model/`, build artifacts, IDE files
- `.coveragerc`: Coverage configuration
- `AUTHORS.rst`: Author information
- `CHANGES.rst`: Changelog
- `LICENSE.txt`: License file
