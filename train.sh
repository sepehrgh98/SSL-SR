#!/encs/bin/tcsh

#SBATCH --job-name=SSL_stage2         # Job name
#SBATCH --output=./logs/%x_%j.out             # Standard output and error log
#SBATCH --nodes=1                              # Number of nodes
#SBATCH --ntasks=1                           # Number of tasks (usually 1 for GPU jobs)
#SBATCH --partition=pt
#SBATCH --mem=30G                    # Adjust memory as needed
#SBATCH --gres=gpu:nvidia_a100_7g.80gb:1

echo "Starting SLURM job script..."

# Purge any loaded modules to start clean
module purge

# Load necessary modules
module load gcc/9.3
module load anaconda3/2023.03/default

# Since the node has CUDA 12.4 installed, we don't need to load an incompatible CUDA version>
echo "Modules loaded successfully."


# Activate the conda environment
conda activate /speed-scratch/se_gham/SSL-SR/SSL-SR_env
if ($status != 0) then
  echo "Failed to activate the Conda environment."
  exit 1
endif

cd /speed-scratch/se_gham/SSL-SR

echo "Conda initialized successfully."

# Debugging outputs
echo "Current working directory: `pwd`"
echo "Checking available Python versions:"
which python
python --version

# Write the Python commands to a temporary script
set temp_script = "check_cuda.py"
cat << EOF > $temp_script

import torch

cuda_available = torch.cuda.is_available()
print(f"CUDA Available: {cuda_available}")

if cuda_available:
    print(f"GPU: {torch.cuda.get_device_name(0)}")
else:
    print("No GPU detected")
EOF

# Execute the Python script
echo "Checking CUDA availability and GPU details from PyTorch:"
python $temp_script

# Clean up temporary script without confirmation
rm -f $temp_script

if ($status != 0) then
  echo "PyTorch could not detect CUDA correctly. Please check your installation."
  exit 1
endif

# Check CUDA Version
echo "---- CUDA Version ----"
python -c "import torch; print('Torch CUDA Version:', torch.version.cuda)"
python -c "import torch; print('CUDA Available:', torch.cuda.is_available())"
python -c "import torch; print('CUDA Device Count:', torch.cuda.device_count())"

# Check nvidia-smi
echo "---- NVIDIA-SMI Output ----"
nvidia-smi

setenv HF_HOME /speed-scratch/se_gham/hf_cache
setenv TRANSFORMERS_CACHE /speed-scratch/se_gham/hf_cache
setenv HF_DATASETS_CACHE /speed-scratch/se_gham/hf_cache/datasets
setenv HF_METRICS_CACHE /speed-scratch/se_gham/hf_cache/metrics
setenv PYTORCH_CUDA_ALLOC_CONF expandable_segments:True




# Start training with debug outputs
echo "Start training at `date`"

setenv ATTN_MODE "xformers"


# WSBSR
# python -m ssl_sr.dataset.test_ssl_codeformer_dataset
# python -m ssl_sr.train_stage1 --config /speed-scratch/se_gham/SSL-SR/ssl_sr/configs/train/train_stage1.yaml
python -m ssl_sr.train_stage2 --config /speed-scratch/se_gham/SSL-SR/ssl_sr/configs/train/train_stage2.yaml



echo "done!"
