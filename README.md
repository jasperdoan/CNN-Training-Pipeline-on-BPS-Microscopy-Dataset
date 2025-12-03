# Classification of Mice Cell Radiation Damage on NASA’s BPS Microscopy Data

This project utilizes a deep learning approach to classify fluorescence microscopy images of mouse fibroblast nuclei damaged by either Iron (Fe) particles or X-rays.

## File Descriptions

### Root Directory
*   **`README.md`**: Overview of the project directory structure and file contents.
*   **`project.ipynb`**: A demo Jupyter notebook that loads the pre-trained model, runs inference on sample data, and visualizes results using Grad-CAM (runs in < 1 min).
*   **`project.html`**: An HTML export of the `project.ipynb` notebook showing the executed code, outputs, and visualizations.
*   **`resnet50_cell_damage_classifier.pth`**: The saved PyTorch state dictionary containing the trained weights of the fine-tuned ResNet-50 model.
*   **`requirements.txt`**: A text file listing the Python dependencies and their versions required to run the project code.
*   **`FinalReport.pdf`**: Report detailing the project objectives, methodology, results, and conclusions.

### Directories
*   **`data/`**: Directory containing a small subset (< 5MB) of sample TIFF images (Fe and X-ray classes) required to run the demonstration notebook. Full dataset is hosted on [AWS S3](https://registry.opendata.aws/bps_microscopy/), can be downloaded there or using this [google drive link](https://drive.google.com/drive/folders/1NBJPOucn8XhIwkao3R7ojT-kbsh9jvjC?usp=drive_link) which is already organized for this project.
*   **`src/`**: Directory containing the individual Python source code scripts developed for the project pipeline.
    *   **`src/bps_module.py`**: Initial testing script used to filter metadata and download the specific high-dose/4hr dataset subset from the AWS S3 bucket. Not important or needed for running the demo notebook.


## Usage Instructions
1. Clone the repository to your local machine.
    ```
    git clone https://github.com/jasperdoan/CNN-Training-Pipeline-on-BPS-Microscopy-Dataset.git
    ```

2. Install the required Python packages using:
    ```
    pip install -r requirements.txt
    ```

3. I recommend using Google Colab to run the `project.ipynb` notebook for ease of setup and execution. You can upload the notebook to google drive. Open it in Google Colab, then add the data folder (`data/`) and the model weights file (`resnet50_cell_damage_classifier.pth`) your active Colab session files, and run the cells sequentially. Otherwise, you can run it in a local Jupyter environment.

4. Follow the steps in the `project.ipynb` notebook to load the model, perform inference on sample images, and visualize the results. You may just click run-all cells in the notebook to see the full demo.

5. `project.html` can be opened in any web browser to view the executed notebook with outputs and visualizations of my results on full dataset training.