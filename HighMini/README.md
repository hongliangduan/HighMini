# MAPPO-Based Cyclic Peptide Design

This project implements a multi-agent reinforcement learning framework for cyclic peptide sequence optimization and design. It includes the cyclic peptide design environment, the MAPPO algorithm, training and sequence-generation scripts, and supporting modules for peptide feature extraction and structural evaluation.

> **Note:** The descriptions below are based on the available filenames and the current project workflow. The exact functions of `afcn.py` and `6iso_af.xlsx` should be confirmed from their source code and workbook contents.

## 1. Project Structure

```text
project/
├── A_maenv.py              # Cyclic peptide design environment
├── A_mappo.py              # MAPPO algorithm and agent implementation
├── A_run_mappo.py          # MAPPO training entry point
├── afcn.py                 # Auxiliary model or computational module
├── ex.py                   # Script for generating 1,000 candidate sequences
├── i_PAEcalculation.py     # iPAE-related calculation utilities
├── pepbert.py              # PepBERT sequence feature extraction
└── 6iso_af.xlsx            # Excel data file
```

## 2. Core Modules

### `A_maenv.py` — Cyclic Peptide Design Environment

This module defines the reinforcement learning environment for cyclic peptide design (e.g., `CNpepEnv`). The training script uses the environment to:

- Initialize the peptide sequence to be optimized.
- Load the target protein structure and select the specified chain.
- Update the peptide sequence according to the actions taken by residue agents.
- Generate observations for the reinforcement learning model.
- Calculate rewards and return environment interaction results.

### `A_mappo.py` — MAPPO Algorithm

This module implements multi-agent proximal policy optimization (MAPPO), including:

- Actor policy networks.
- A centralized Critic value network.
- Rollout collection.
- Advantage estimation and PPO policy updates.
- Model checkpoint saving.

If the circular positional encoding (CPE) version is used, the feature dimensions should be configured as follows:

| Component | Features | Dimension |
|---|---|---:|
| PepBERT residue representation | Per-residue sequence features | 320 |
| Circular positional encoding (CPE) | Per-residue positional features | 3 |
| Actor input | Concatenated PepBERT features and CPE | 323 |
| Centralized Critic input | Original global PepBERT features | 320 |

For each residue \(i\), the 3-dimensional positional encoding is concatenated to the end of its PepBERT feature vector:

```python
actor_input_i = np.concatenate(
    [pepbert_feature_i, cyclic_position_i],
    axis=-1
)
```

**Important:** If the current `A_mappo.py` implementation does not include CPE concatenation, the Actor input dimension remains 320. It should be set to 323 only after the concatenation has actually been implemented in the model. In the training script, `OBS_DIM` refers to the raw observation dimension returned by the environment and should normally remain 320.

### `A_run_mappo.py` — Training Entry Point

This script configures the training parameters, initializes the environment and MAPPO agent, runs the training loop, records training metrics, and saves model checkpoints.

Key configuration parameters include:

| Parameter | Description |
|---|---|
| `CUDA_VISIBLE_DEVICES` | GPU assigned to the training process |
| `SEED` | Random seed |
| `INIT_PEPTIDE` | Initial cyclic peptide sequence |
| `PROTEIN_SEQUENCE` | Path to the target protein structure file |
| `CHAIN_ID` | Target protein chain identifier |
| `TOTAL_UPDATES` | Total number of training updates |
| `ROLLOUT_STEPS` | Number of environment interaction steps collected per update |
| `OBS_DIM` | Raw observation dimension returned by the environment |
| `ACTION_DIM` | Action-space dimension for each residue agent |
| `HIDDEN_DIM` | Hidden-layer dimension of the Actor and Critic |
| `SAVE_INTERVAL` | Model checkpoint saving interval |
| `SAVE_DIR` | Directory for model checkpoints |
| `LOG_FILE` | Path to the training log CSV file |

### `pepbert.py` — PepBERT Feature Extraction

This module extracts or processes PepBERT representations of peptide sequences and provides sequence features for the reinforcement learning environment and policy networks. The exact input format, model checkpoint path, and output dimensions should be confirmed from the implementation.

### `i_PAEcalculation.py` — iPAE Calculation

This module provides utilities for calculating or processing interface predicted aligned error (iPAE)-related metrics. Check the source code for the required structure-file format, chain-ID conventions, and output fields.

### `afcn.py`, `ex.py`, and `6iso_af.xlsx`

- `afcn.py`: An auxiliary model or computational module. Its precise role should be determined from the classes and functions defined in the source code.
- `ex.py`: **Batch sequence-generation script.** It uses a trained model to generate 1,000 cyclic peptide candidate sequences. Before running it, check the model checkpoint path, initial sequence, target protein and chain ID, sampling parameters, and output path. After generation, verify the number of sequences, sequence lengths, duplicates, and amino acid composition.
- `6iso_af.xlsx`: An Excel data file. Its worksheet names, field definitions, and relationship to the 6ISO target task should be confirmed from the workbook contents.

## 3. Environment and Dependencies

The project uses the following major Python components:

- Python
- PyTorch
- NumPy
- tqdm
- PepBERT and its dependencies
- Structure-prediction, structural-evaluation, and molecular-simulation tools used in the project workflow

Use the computational environment in which the required PepBERT checkpoints, target structures, and relevant structural evaluation tools have been configured. Since CUDA, PyTorch, and model dependencies may differ between machines, check the actual imports and model-loading configurations in the source files before installing packages. Avoid assuming fixed package versions without verification.

## 4. Configuration Before Training

Before starting training, open `A_run_mappo.py` and check or update the following settings:

```python
# GPU
os.environ["CUDA_VISIBLE_DEVICES"] = "1"

# Initial peptide sequence
INIT_PEPTIDE = "AAAAAAAA"

# Target protein structure
PROTEIN_SEQUENCE = "/path/to/target.pdb"

# Target protein chain
CHAIN_ID = "A"

# Training parameters
TOTAL_UPDATES = 1000
ROLLOUT_STEPS = 20

# Raw PepBERT feature dimension
OBS_DIM = 320

# Action space and network hidden layer
ACTION_DIM = 20
HIDDEN_DIM = 256
```

Make sure that the target PDB file exists, the chain ID is correct, and the residue numbering used by the environment is consistent with the peptide design task.

## 5. Running Training

Run the following command from the project directory:

```bash
python A_run_mappo.py
```

If you use a Conda environment, activate it first:

```bash
conda activate <your_environment>
python A_run_mappo.py
```

During training, the script collects rollout data, updates the MAPPO networks, records training metrics, and saves the best and intermediate model checkpoints according to the configured schedule.

## 6. Training Outputs

The output locations are controlled by `SAVE_DIR` and `LOG_FILE` in `A_run_mappo.py`.

Typical outputs include:

- Best model checkpoint (`best`).
- Periodic model checkpoints (e.g., `update_1000`).
- Final model checkpoint (`final`).
- Training log in CSV format.

The training log typically records:

- `update`
- `mean_reward`
- `max_reward`
- `min_reward`
- `actor_loss`
- `critic_loss`
- `entropy`
- `total_loss`
- `best_reward`
- `best_update`
- `elapsed_sec`

## 7. Checks for the CPE-Enabled Version

If training with circular positional encoding (CPE), verify the following before starting a long training run:

1. The training script imports the MAPPO implementation that includes CPE.
2. The environment continues to return 320-dimensional raw PepBERT features for each residue.
3. The MAPPO implementation concatenates the 3-dimensional CPE vector to the end of each residue-level feature vector.
4. The Actor input dimension is 323.
5. The Centralized Critic input dimension remains 320, if it is designed to use only the original global PepBERT features.
6. The model checkpoint matches the current network architecture. A checkpoint from the original 320-dimensional Actor cannot be loaded directly into a 323-dimensional Actor unless an explicit and validated weight-migration procedure is implemented.

Run a short test first to confirm that observation dimensions, action dimensions, reward returns, and model saving all work as expected. Then start the full training run.

## 8. Reproducibility and Notes

- Set and record the random seed.
- Record the target protein PDB path, chain ID, and initial peptide sequence.
- Use separate checkpoint directories and log files for models with and without CPE to prevent accidental overwriting.
- After changing the Actor or Critic architecture, retrain the model or use a validated weight-migration procedure.
- Before training, verify GPU availability and confirm that the PepBERT checkpoint and target structure can be loaded.
- Save structural prediction and molecular simulation results separately, together with the corresponding peptide sequence, model version, and parameter settings.

---

This README can be further refined by checking the actual source code of `afcn.py`, `ex.py`, and `i_PAEcalculation.py`, and documenting their exact functions, input/output formats, and execution procedures.
