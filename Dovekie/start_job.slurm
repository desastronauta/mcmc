#!/bin/bash
#SBATCH --job-name=Do7
##BATCH --partition=milliways-int	 # Partition where the job will be run
##SBATCH --nodelist=milliways01     # choose node
##SBATCH --partition=atabey-ext
#SBATCH --nodes=1
#SBATCH --ntasks=50
#SBATCH --cpus-per-task=1
### SBATCH --ntasks-per-node=1


###SBATCH --time=24:00:00
#SBATCH --mail-type=FAIL,END
###SBATCH --mail-user=camilo.crisman98@gmail.com
echo -e "\n## Job started $(date +'%d-%m-%Y as %T') #####################\n"

#SBATCH --output=./%x_%A.out
#SBATCH --error=./%x_%A.err
echo "Running in directory: $(pwd)"
echo "Node: $(hostname)"

################################################################################
echo -e "\n## Active jobs $USER: \n"
squeue -a -u $USER 
echo -e "\n## Execution node: $(hostname -s) \n"

echo -e "\n## Submit dir:   $SLURM_SUBMIT_DIR \n"
echo -e "\n## Scratch:     $SCRATCH \n"
echo -e "\n## input:                $INP \n"

##########################################

cd $SLURM_SUBMIT_DIR
source /home/camilo/miniconda3/bin/activate
conda activate cocoa

export OMP_NUM_THREADS=1 #${SLURM_CPUS_PER_TASK} # change the number of threads
export BLAS_NUM_THREADS=1 #${SLURM_CPUS_PER_TASK}

python3 ptemcee7_dove.py

echo -e "\n## Job done: $(date +'%d-%m-%Y as %T') ########"

