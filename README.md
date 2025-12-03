# Classification of Mice Cell Radiation Damage on NASA’s BPS Microscopy Data

This project utilizes a deep learning approach to classify fluorescence microscopy images of mouse fibroblast nuclei damaged by either Iron (Fe) particles or X-rays.

## File Descriptions

### Root Directory
*   **`README.md`**: This file, providing an overview of the project directory structure and file contents.
*   **`project.ipynb`**: A demonstration Jupyter notebook that loads the pre-trained model, runs inference on sample data, and visualizes results using Grad-CAM (runs in < 1 min).
*   **`project.html`**: An HTML export of the `project.ipynb` notebook showing the executed code, outputs, and visualizations.
*   **`resnet50_cell_damage_classifier.pth`**: The saved PyTorch state dictionary containing the trained weights of the fine-tuned ResNet-50 model.

### Directories
*   **`data/`**: Directory containing a small subset (< 5MB) of sample TIFF images (Fe and X-ray classes) required to run the demonstration notebook.
*   **`src/`**: Directory containing the individual Python source code scripts developed for the project pipeline.
    *   **`src/bps_module.py`**: Initial testing script used to filter metadata and download the specific high-dose/4hr dataset subset from the AWS S3 bucket.