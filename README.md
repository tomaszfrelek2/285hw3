# 285hw3
DDPM on histopathology images
Files
run_ddpm.ipynb: Colab notebook that runs everything: data, training, FID/IS, plots and sample images.
data.py: downloads the Kaggle dataset, loads the Histopathology images at 64×64, and does augmentation.
model.py: the U-Net that predicts the noise.
diffusion.py: the noise schedule, training loss, and DDPM/DDIM samplers.
train.py: the training loop with EMA, checkpointing and resuming, and FID/IS during training.
metrics.py: FID and Inception Score with PyTorch-Ignite, plus a real-vs-real baseline.
plots.py: loss curves, FID/IS curves and image grids.
utils.py: seeding, device and mixed-precision setup, and JSON saving.
How to run
Upload the seven .py files to MyDrive/ddpm_histo/code on Google Drive.
In Colab, add your Kaggle API token as a secret named KAGGLE_API_TOKEN.
Open run_ddpm.ipynb in Colab, select a GPU runtime, and click Runtime → Run all.

Outputs (checkpoint, figures, metrics.json, run_info.json) are saved to MyDrive/ddpm_histo. If Colab disconnects, run all cells again and training resumes from the last checkpoint. Settings are constants at the top of data.py, diffusion.py and train.py, and the UNet defaults in model.py.
