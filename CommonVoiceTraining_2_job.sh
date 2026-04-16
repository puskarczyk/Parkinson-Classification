#!/bin/bash -l
## Nazwa zlecenia
#SBATCH -J CommonVoiceTraining
#SBATCH -N 1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=4
#SBATCH --mem-per-cpu=32G
#SBATCH --time=48:00:00
#SBATCH -A YOUR_GRANT_ID
## Specyfikacja partycji
#SBATCH -p YOUR_PARTITION
#SBATCH --gres=gpu:1  
#SBATCH --output="outputTraining_%j.out"
#SBATCH --error="errorTraining_%j.err"

cd $SLURM_SUBMIT_DIR

module purge
module load FFmpeg/6.0
module load ML-bundle/25.04

module unload cuDNN


GROUP_DIR=/net/storage/pr3/plgrid/YOUR_USER_HERE


VENV_DIR=$GROUP_DIR/venv_compute

# Sprawdzenie czy wirtualne środowisko istanieje
if [ ! -d "$VENV_DIR" ]; then
    echo "Creating virtual environment..."
    python3 -m venv $VENV_DIR
else
    echo "Virtual environment already exists"
fi

source $VENV_DIR/bin/activate

# Ustawienia cache pip i matplotlib 
export PIP_CACHE_DIR=$GROUP_DIR/pip_cache
mkdir -p $PIP_CACHE_DIR

export MPLCONFIGDIR=$VENV_DIR/matplotlib_config
mkdir -p $MPLCONFIGDIR

# Instalacja dodatkowych pakietów 
is_installed() {
    python3 -c "import $1" >/dev/null 2>&1
}

REQUIRED_PKGS=("numpy" "torch" "torchvision" "torchaudio" "pandas" "matplotlib" "pydub" "soundfile")

MISSING=false
for pkg in "${REQUIRED_PKGS[@]}"; do
    if ! is_installed $pkg; then
        echo "Missing: $pkg"
        MISSING=true
    fi
done

if [ "$MISSING" = true ]; then
    echo "Installing missing packages..."
    pip install --upgrade pip
    pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu128
    pip install numpy pandas matplotlib pydub soundfile
else
    echo "All required packages installed"
fi

# Sprawdzenie dostępności GPU 
python3 -c "
import torch
print('Torch version:', torch.__version__)
print('CUDA available:', torch.cuda.is_available())
if torch.cuda.is_available():
    print('CUDA build version:', torch.version.cuda)
    print('cuDNN version:', torch.backends.cudnn.version())
    print('Number of GPUs:', torch.cuda.device_count())
    print('GPU name:', torch.cuda.get_device_name(0))
else:
    print('CUDA NOT AVAILABLE!')
"


echo "Starting training script..."

python3 -u CommonVoiceTraining_4.py --train --csv commonvoice_preprocessed.csv