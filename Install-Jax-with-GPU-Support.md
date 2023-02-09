# Prepare Conda Environment
```bash
conda create -n <env_name> python=3.10
conda activate <env_name>
conda install -c conda-forge cudatoolkit cudnn
```

# Install Jax 
Make sure you are still in `<env_name>`
```bash
conda install jax cuda-nvcc -c conda-forge -c nvidia
```
According to official [documentation](https://github.com/google/jax#:~:text=The%20channel%20order%20above%20is%20important%20(conda%2Dforge%20before%20nvidia).%20We%20are%20working%20on%20simplifying%20this.), **the order of `jax` and `cuda-nvcc` is important**.

# Verify GPU
```python
python -c "import jax; print(jax.devices())"
```